#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import random
import sys
import os

import torch
import transformers
from transformers import AutoModelForCausalLM, set_seed
from datasets import load_dataset, DatasetDict

from alignment import (
    DataArguments,
    DPOConfig,
    H4ArgumentParser,
    ModelArguments,
    apply_chat_template,
    decontaminate_humaneval,
    get_checkpoint,
    get_datasets,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
    get_tokenizer,
    is_adapter_model,
)
from peft import PeftConfig, PeftModel
from distillm_trainer import DistiLLMTrainer

logger = logging.getLogger(__name__)


def main():
    parser = H4ArgumentParser((ModelArguments, DataArguments, DPOConfig))
    model_args, data_args, training_args = parser.parse()

    #######
    # Setup
    #######
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    # logger.setLevel(log_level)
    logger.setLevel(logging.ERROR)
    
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process the small summary:
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Data parameters {data_args}")
    logger.info(f"Training/evaluation parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = get_checkpoint(training_args)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    # Set seed for reproducibility
    set_seed(training_args.seed)

    ###############
    # Load datasets
    ###############
    raw_datasets = get_datasets(
        data_args,
        splits=data_args.dataset_splits,
        configs=data_args.dataset_configs,
        columns_to_keep=["messages", "chosen", "rejected", "prompt", "completion", "label"],
    )
    logger.info(
        f"Training on the following splits: {[split + ' : ' + str(dset.num_rows) for split, dset in raw_datasets.items()]}"
    )
    column_names = list(raw_datasets["train"].features)

    # print('column_names', column_names, '\n', raw_datasets)
    # print(raw_datasets['train'][0])

    # return 
    # #####################################
    # Load tokenizer and process datasets
    #####################################
    data_args.truncation_side = "left"  # Truncate from left to ensure we don't lose labels in final turn
    tokenizer = get_tokenizer(model_args, data_args)

    #####################
    # Apply chat template
    #####################
    raw_datasets = raw_datasets.map(
        apply_chat_template,
        fn_kwargs={
            "tokenizer": tokenizer,
            "task": "dpo",
            "auto_insert_empty_system_msg": data_args.auto_insert_empty_system_msg,
        },
        num_proc=data_args.preprocessing_num_workers,
        remove_columns=column_names,
        desc="Formatting comparisons with prompt template",
        load_from_cache_file=False  # 关键参数
    )

    print(raw_datasets, 'this is row datas')
    ##########################
    # Decontaminate benchmarks
    ##########################
    num_raw_train_samples = len(raw_datasets["train"])
    raw_datasets = raw_datasets.filter(
        decontaminate_humaneval,
        fn_kwargs={"text_column": "text_chosen"},
        batched=True,
        batch_size=10_000,
        num_proc=1,
        desc="Decontaminating HumanEval samples",
    )
    num_filtered_train_samples = num_raw_train_samples - len(raw_datasets["train"])
    logger.info(
        f"Decontaminated {num_filtered_train_samples} ({num_filtered_train_samples/num_raw_train_samples * 100:.2f}%) samples from the training set."
    )

    # Replace column names with what TRL needs, text_chosen -> chosen and text_rejected -> rejected
    for split in ["train", "test"]:
        raw_datasets[split] = raw_datasets[split].rename_columns(
            {"text_prompt": "prompt", "text_chosen": "chosen", "text_rejected": "rejected"}
        )

    # Log a few random samples from the training set:
    for index in random.sample(range(len(raw_datasets["train"])), 3):
        logger.info(f"Prompt sample {index} of the raw training set:\n\n{raw_datasets['train'][index]['prompt']}")
        logger.info(f"Chosen sample {index} of the raw training set:\n\n{raw_datasets['train'][index]['chosen']}")
        logger.info(f"Rejected sample {index} of the raw training set:\n\n{raw_datasets['train'][index]['rejected']}")

    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    quantization_config = get_quantization_config(model_args)

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )

    model = model_args.model_name_or_path
    # print('1、==='*10, is_adapter_model(model, model_args.model_revision) is True)

    if is_adapter_model(model, model_args.model_revision) is True:
        logger.info(f"Loading SFT adapter for {model_args.model_name_or_path=}")
        peft_config = PeftConfig.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)
        model_kwargs = dict(
            revision=model_args.base_model_revision,
            trust_remote_code=model_args.trust_remote_code,
            attn_implementation=model_args.attn_implementation,
            torch_dtype=torch_dtype,
            use_cache=False if training_args.gradient_checkpointing else True,
            device_map=get_kbit_device_map() if quantization_config is not None else None,
            quantization_config=quantization_config,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            **model_kwargs,
        )
        model = PeftModel.from_pretrained(
            base_model,
            model_args.model_name_or_path,
            revision=model_args.model_revision,
        )
        model_kwargs = None


    if model_args.ref_model_name_or_path is None:
        ref_model = model
    else:
        ref_model = model_args.ref_model_name_or_path
    ref_model_kwargs = model_kwargs
    print(model)            # 模型路径
    print(ref_model)        # 模型路径
    print(model_kwargs)     # {'revision': 'main', 'trust_remote_code': False, 'attn_implementation': 'flash_attention_2', 'torch_dtype': None, 'use_cache': False, 'device_map': None, 'quantization_config': None}
    print(ref_model_kwargs) # {'revision': 'main', 'trust_remote_code': False, 'attn_implementation': 'flash_attention_2', 'torch_dtype': None, 'use_cache': False, 'device_map': None, 'quantization_config': None}
    # print(raw_datasets)     # DatasetDict 包含 train test两个数据集，每个数据集中包含 prompt, chosen ,rejected 三个字段
    # print(raw_datasets['train'][0]) # 拼接好模版的文本 {'prompt': '<|im_start|>system\n<|im_end|>\n<|im_start|>user\nWhat is the relationship between sleep apnea and cardiovascular disease? How does sleep apnea affect your heart health, and what are some common symptoms of this condition? What are some treatment options available for sleep apnea?<|im_end|>\n', 'chosen': "<|im_start|>assistant\nSleep apnea and cardiovascular disease (CVD) have a significant relationship, and the impact of sleep apnea on heart health is a critical area of concern. Here’s a detailed look at how sleep apnea affects heart health, its symptoms, and the available treatment options:\n\n### How Sleep Apnea Affects Heart Health\n\n1. **Hypoxia and Reoxygenation**: During sleep apnea, repeated episodes of breathing cessation (apneas) lead to intermittent hypoxia (low oxygen levels) and reoxygenation. This can cause oxidative stress and inflammation, which are known risk factors for CVD.\n\n2. **Increased Blood Pressure**: The sudden drops in oxygen levels during apneas can trigger the release of stress hormones, such as adrenaline, which can increase blood pressure. Chronic high blood pressure (hypertension) is a major risk factor for heart disease.\n\n3. **Cardiac Arrhythmias**: Sleep apnea can disrupt the heart's normal rhythm, leading to arrhythmias, including atrial fibrillation. These irregular heartbeats can increase the risk of stroke and other cardiovascular complications.\n\n4. **Atherosclerosis**: The chronic inflammation and oxidative stress associated with sleep apnea can contribute to the development of atherosclerosis, the buildup of plaque in the arteries, which can lead to heart attacks and strokes.\n\n5. **Heart Failure**: The repeated episodes of hypoxia and increased workload on the heart can lead to structural changes in the heart, such as left ventricular hypertrophy, which can eventually result in heart failure.\n\n### Common Symptoms of Sleep Apnea\n\n1. **Loud Snoring**: One of the most common and recognizable symptoms.\n2. **Pauses in Breathing**: Family members or bed partners may notice periods where breathing stops.\n3. **Gasping or Choking**: Awaking with a sensation of gasping or choking.\n4. **Daytime Sleepiness**: Excessive daytime sleepiness, even after a full night's sleep.\n5. **Morning Headaches**: Headaches upon waking.\n6. **Difficulty Concentrating**: Problems with attention and memory.\n7. **Irritability**: Mood changes and irritability.\n8. **Night Sweats**: Experiencing sweating during the night.\n\n### Treatment Options for Sleep Apnea\n\n1. **Continuous Positive Airway Pressure (CPAP)**: A machine that delivers a steady stream of air through a mask to keep the airway open during sleep. This is the most common and effective treatment for moderate to severe sleep apnea.\n\n2. **Oral Appliances**: Devices worn in the mouth to help keep the airway open by repositioning the jaw or tongue. These are often used for mild to moderate sleep apnea.\n\n3. **Lifestyle Changes**: Weight loss, avoiding alcohol and sedatives before bedtime, and sleeping on your side can help reduce the severity of sleep apnea.\n\n4. **Positional Therapy**: Using devices or techniques to encourage sleeping in positions that reduce the likelihood of airway obstruction.\n\n5. **Surgery**: In some cases, surgical options may be considered to remove or reposition tissues that are causing the airway to collapse. This can include procedures like uvulopalatopharyngoplasty (UPPP), maxillomandibular advancement, and tracheostomy.\n\n6. **CPAP Alternatives**: For those who cannot tolerate CPAP, alternative positive airway pressure devices like BiPAP (bilevel positive airway pressure) or APAP (automated positive airway pressure) may be used.\n\n### Conclusion\n\nSleep apnea is a serious condition that can significantly impact heart health. Recognizing the symptoms and seeking appropriate treatment is crucial to reducing the risk of cardiovascular disease and improving overall quality of life. If you suspect you have sleep apnea, consult a healthcare provider for a proper diagnosis and treatment plan.<|im_end|>\n", 'rejected': "<|im_start|>assistant\nSleep apnea is a common sleep disorder that affects a person's ability to breathe normally during sleep. It has been closely linked to cardiovascular disease (CVD) and can significantly impact heart health. Here's a detailed look at the relationship between sleep apnea and cardiovascular disease, along with common symptoms and treatment options:\n\n### Relationship Between Sleep Apnea and Cardiovascular Disease\n\n1. **Increased Cardiovascular Risk**: Sleep apnea is associated with an increased risk of developing cardiovascular conditions such as hypertension, coronary artery disease, and stroke. The intermittent hypoxia (repeated periods of reduced oxygen supply) and hypercapnia (high levels of carbon dioxide) that occur during sleep apnea episodes can lead to chronic inflammation, endothelial dysfunction, and systemic oxidative stress, all of which contribute to cardiovascular damage.\n\n2. **Hypertension**: One of the most well-established links between sleep apnea and cardiovascular disease is hypertension. The repeated episodes of apnea and hypopnea (partial breath cessation) lead to intermittent hypoxia, which can cause the release of stress hormones like epinephrine and norepinephrine, leading to increased blood pressure.\n\n3. **Coronary Artery Disease**: The chronic hypoxia and the associated inflammatory response can contribute to atherosclerosis, which is the buildup of plaque in the arteries, increasing the risk of coronary artery disease.\n\n4. **Heart Failure**: Sleep apnea can lead to left ventricular hypertrophy (enlargement of the heart muscle) and contribute to the development of heart failure.\n\n### Common Symptoms of Sleep Apnea\n\n1. **Excessive Daytime Sleepiness**: This is one of the most common symptoms. Even after a full night's sleep, individuals with sleep apnea may feel tired and have difficulty staying awake during the day.\n\n2. **Snoring**: While not everyone who snores has sleep apnea, it is a common symptom. Snoring is often more pronounced in sleep apnea, and it can be accompanied by pauses in breathing.\n\n3. **Choking or Gasping During Sleep**: These are signs that breathing has stopped and has been restarted, often due to the body's natural reflexes.\n\n4. **Waking Up with a Dry Mouth or Sore Throat**: This can be a consequence of mouth breathing during the night.\n\n5. **Headaches, especially in the morning**: Often caused by the repeated cycles of low oxygen and increased carbon dioxide levels.\n\n6. **Difficulty Concentrating**: This can affect job performance and daily activities.\n\n7. **Mood Changes**: Including irritability, depression, and anxiety.\n\n### Treatment Options for Sleep Apnea\n\n1. **Continuous Positive Airway Pressure (CPAP)**: This is the most common and effective treatment for sleep apnea. It involves wearing a mask during sleep that delivers a steady stream of air to help keep the airway open.\n\n2. **Oral Appliance Therapy**: A custom-made mouthpiece can help maintain an open, unobstructed airway during sleep. These devices are worn only during sleep.\n\n3. **Positional Therapy**: For individuals whose sleep apnea is worsened by sleeping on their back, using a special pillow or device that encourages sleeping on the side can be effective.\n\n4. **Surgery**: In some cases, surgical procedures can be used to remove excess tissue from the airway or to correct structural issues that are contributing to the sleep apnea. This is often considered as a last resort.\n\n5. **Lifestyle Changes**: Losing weight, quitting smoking, and avoiding alcohol and sedatives can help reduce the severity of sleep apnea. Regular exercise can also be beneficial.\n\n6. **Behavioral Therapy**: This can include relaxation techniques, stress management, and breathing exercises to improve sleep quality.\n\nRegularly consulting with a healthcare provider is crucial to managing sleep apnea effectively and to address any potential cardiovascular complications.<|im_end|>\n"}
    # print('=============================')
    # return 
    #########################
    # Instantiate DPO trainer
    #########################
    trainer = DistiLLMTrainer(
        model,
        ref_model,
        model_init_kwargs=model_kwargs,
        ref_model_init_kwargs=ref_model_kwargs,
        args=training_args,
        beta=training_args.beta,
        train_dataset=raw_datasets["train"],
        eval_dataset=raw_datasets["test"],
        tokenizer=tokenizer,
        max_length=training_args.max_length,
        max_prompt_length=training_args.max_prompt_length,
        peft_config=get_peft_config(model_args),
        loss_type=training_args.loss_type,
        force_use_ref_model=True,
    )

    ###############
    # Training loop
    ###############
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(raw_datasets["train"])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    logger.info("*** Training complete ***")

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Save everything else on main process
    kwargs = {
        "finetuned_from": model_args.model_name_or_path,
        "dataset": list(data_args.dataset_mixer.keys()),
        "dataset_tags": list(data_args.dataset_mixer.keys()),
        "tags": ["alignment-handbook"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(raw_datasets["test"])
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    if training_args.push_to_hub is True:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)

    logger.info("*** Training complete! ***")


if __name__ == "__main__":
    os.environ["WANDB_DISABLED"] = "true"
    main()