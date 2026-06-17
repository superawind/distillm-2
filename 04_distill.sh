export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export CUDA_VISIBLE_DEVICES=1,4,5
# --main_process_port=8012 
# 单线程处理好数据，然后多线程开始 训练
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml --num_processes=8 src/run_distillm.py training_configs/qwen3-8b-base-distillm2.yaml 
# accelerate launch --config_file accelerate_configs/deepspeed_zero3_test.yaml --num_processes=1 src/run_distillm.py training_configs/qwen3-8b-distillm2-test.yaml 
