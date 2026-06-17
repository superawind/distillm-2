import os
import json
import time
import random


# 172.8.94.114:8011


from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed


def get(query, idx):
    openai_api_key = "EMPTY"
    # openai_api_base = "http://172.8.94.80:8027/v1"
    openai_api_base = "http://172.8.217.79:8032/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    
    # query 传入的是字典
    # cur_query = base_prompt.format(query=query)
    # print(cur_query)

    try:
        completion = client.chat.completions.create(
            model="/workspace/zxd/Qwen/Qwen3-32B",
            messages=[
                # {'role': 'system', 'content': 'You are a helpful assistant.'},
                {"role": "user", "content": query['instruction'] + '\n' + query['input']},
            ],
            # temperature=0.6,
            temperature=0.6,
            top_p=0.95,
            # top_k=20,
            max_tokens=8192,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": True},
                # "separate_reasoning": True
            }
        )
        content = completion.choices[0].message.content
        finish_reason = completion.choices[0].finish_reason
        output_len = completion.usage.completion_tokens
    except Exception as e:
        print('miss an error......................', e)
        content = ''; finish_reason = 'length'; output_len = 0
    
    return {'id': idx, 'instruction':query['instruction'], 'input': query['input'], 'output' : query['output'],'res_from_32B_Distill':content, 'finish_reason' : finish_reason, 'output_tokens': output_len}
    # return {'id': idx, 'instruction':query, 'input': '', 'output' : content, 'finish_reason' : finish_reason, 'output_tokens': output_len}
    # return {'id': idx, 'instruction':query['instruction'], 'choice': query['output'], 'reject' : content, 'finish_reason' : finish_reason, 'output_tokens': output_len}

def read_gene_data(path, save_path):
    # with open(path, 'r', encoding='utf8') as f:
    # ['question_id', 'category', 'turns', 'question_title', 'public_test_cases', 'private_test_cases', 'original_json', 'release_date', 'citation', 'task', 'livebench_release_date', 'livebench_removal_date', 'remainder', 'solution', 'partial_solution']
    datas = load_dataset('parquet', data_files = [path], split='train')
    # print(datas['turns'][0][0])

    cur_ = [elem[0] for elem in datas['turns']] * 5
    # print(cur_[0])
    # return 
    # res = get('你好，你是谁', 0)
    # print(res)
    # return 
    
    results = []
    with open(save_path, 'a', encoding='utf8') as f_save:
        with ThreadPoolExecutor(max_workers=40) as executor:  # 可调整线程数
            futures = {executor.submit(get, query, i): query for i, query in enumerate(cur_)}
            with tqdm(total=len(cur_)) as pbar:
                for future in as_completed(futures):
                    results.append(future.result())
                    f_save.write(json.dumps(future.result(), ensure_ascii=False)+'\n')
                    f_save.flush()
                    pbar.update(1)

                # for elem in results:

def get_answer_from_api():
    path = '/code/zhaoxudong03/Train/LLaMA-Factory/data/AM-thinking-25w-concat-rw-livebench.json'

    with open(path, 'r', encoding='utf8') as f:
        questions = json.load(f)
    
    print('total_nums:::', len(questions))
    # 对所有的 query 发送请求，获取答案
    # print('数据量：：：', len(questions))
    # random.shuffle(questions)
    # cur_datas = questions[4000:]
    cur_datas = questions
    for idx in range(0, len(cur_datas), 1000):
        start = idx
        end = min(start+1000, len(cur_datas))
        cur_ = cur_datas[start: end]
        # ori_ = cur_datas[start: end]
        
        results = []
        with ThreadPoolExecutor(max_workers=200) as executor:  # 可调整线程数
            futures = {executor.submit(get, query, i+idx): query for i, query in enumerate(cur_)}
            with tqdm(total=len(cur_)) as pbar:
                for future in as_completed(futures):
                    results.append(future.result())
                    pbar.update(1)

        save_path = '/code/zhaoxudong03/Train/LLaMA-Factory/data/zxd/distill/distill_32B_AWQ_response.json'
        with open(save_path, 'a', encoding='utf8') as f_save:
            for elem in results:
                f_save.write(json.dumps(elem, ensure_ascii=False)+'\n')



if __name__ == '__main__':
    # read_gene_data('/code/zhaoxudong03/Train/LLaMA-Factory/data/zxd/livebench_data/language/test-00000-of-00001.parquet', '/code/zhaoxudong03/Train/LLaMA-Factory/data/zxd/datas/livebench_rewrite_think/language_datas_by_32B.json')
    # dpo_prompt_rewrite('/code/zhaoxudong03/Train/LLaMA-Factory/data/zxd/dpo/ori_if_prompts.json')
    get_answer_from_api()