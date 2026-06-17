import os
import json
import datasets
from datasets import load_dataset, concatenate_datasets, DatasetDict
from tqdm import tqdm
import argparse


def main(args):
    teacher_data = load_dataset('json', data_files=args.teacher_file, split='train')
    student_data = load_dataset('json', data_files=args.student_file, split='train')

    # make sure the pair
    samples = []
    dict_teacher = {x['prompt']: str(x) for x in teacher_data}
    dict_student = {x['prompt']: str(x) for x in student_data}

    for p in teacher_data['prompt']:
        try:
            chosen, rejected = eval(dict_teacher[p]), eval(dict_student[p])
            chosen = [
                {"content": p, "role": "user"},
                {"content": chosen['generated_text'], "role": "assistant"}
            ]
            rejected = [
                {"content": p, "role": "user"},
                {"content": rejected['generated_text'], "role": "assistant"}
            ]
            samples.append({"prompt": p, "chosen": chosen, "rejected": rejected})

        except:
            continue

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    with open(f'{args.output_dir}/train.json', 'w') as json_file:
        json.dump(samples, json_file)

    dataset = DatasetDict({
        'train': load_dataset('json', data_files=f'{args.output_dir}/train.json', split='train'),
        'test': load_dataset('json', data_files=f'{args.output_dir}/train.json', split='train').select(range(500)),
    })
    dataset.save_to_disk(args.output_dir)
    print (f"Binarized datasets save to {os.path.join(args.output_dir)}")

def data_change(parse_args):
    datas = []
    dict_teacher = {}; dict_student = {}
    with open(args.teacher_file, 'r', encoding='utf8') as f:
        for line in f.readlines():
            cur_ = json.loads(line)
            # cur_ = {'prompt': cur_['instruction'] + '\n' + cur_['input'], 'output': cur_['output']}
            # datas.append(cur_)
            # dict_teacher[cur_['instruction'] + '\n' + cur_['input']] =  line
            dict_teacher[cur_['instruction']] =  line
    
    with open(args.student_file, 'r', encoding='utf8') as f:
        for line in f.readlines():
            cur_ = json.loads(line)
            # cur_ = {'prompt': cur_['instruction'] + '\n' + cur_['input'], 'output': cur_['output']}
            # datas.append(cur_)
            # dict_student[cur_['instruction'] + '\n' + cur_['input']] =  line
            dict_student[cur_['instruction']] =  line

    samples = []; error = 0
    for p in dict_teacher:
        try:
            chosen, rejected = eval(dict_teacher[p]), eval(dict_student[p])
            if chosen['output'] == '' or rejected['output'] == '':
                error += 1
                continue
            chosen = [
                {"content": p, "role": "user"},
                # {"content": chosen['res_from_32B_Distill'], "role": "assistant"}
                {"content": chosen['output'], "role": "assistant"}
            ]
            rejected = [
                {"content": p, "role": "user"},
                # {"content": rejected['res_from_8B_Distill'], "role": "assistant"}
                {"content": rejected['output'], "role": "assistant"}
            ]
            samples.append({"prompt": p, "chosen": chosen, "rejected": rejected})
            # print(samples)
            # return 

            if len(samples) >= 200:
                break

        except:
            continue
    
    print('errors::', error, 'datas length:::', len(samples))
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    with open(f'{args.output_dir}/train.json', 'w') as json_file:
        json.dump(samples, json_file)

    dataset = DatasetDict({
        'train': load_dataset('json', data_files=f'{args.output_dir}/train.json', split='train'),
        'test': load_dataset('json', data_files=f'{args.output_dir}/train.json', split='train').select(range(50)),
    })
    dataset.save_to_disk(args.output_dir)
    print (f"Binarized datasets save to {os.path.join(args.output_dir)}")

def main_myself(args):
    datas = []
    dict_teacher = {}
    with open(args.teacher_file, 'r', encoding='utf8') as f:
        for line in f.readlines():
            cur_ = json.loads(line)
            # cur_ = {'prompt': cur_['instruction'] + '\n' + cur_['input'], 'output': cur_['output']}
            # datas.append(cur_)
            dict_teacher[cur_['instruction'] ] =  line
    samples = []
    for p in dict_teacher:
        try:
            cur_line = eval(dict_teacher[p])
            chosen = [
                {"content": p, "role": "user"},
                {"content": cur_line['choice'], "role": "assistant"}
            ]
            rejected = [
                {"content": p, "role": "user"},
                {"content": cur_line['reject'], "role": "assistant"}
            ]
            samples.append({"prompt": p, "chosen": chosen, "rejected": rejected})

        except:
            continue

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    with open(f'{args.output_dir}/train.json', 'w') as json_file:
        json.dump(samples, json_file)

    dataset = DatasetDict({
        'train': load_dataset('json', data_files=f'{args.output_dir}/train.json', split='train'),
        'test': load_dataset('json', data_files=f'{args.output_dir}/train.json', split='train').select(range(500)),
    })
    # /code/zhaoxudong03/Train/distillm-2/datas
    dataset.save_to_disk(args.output_dir)
    print (f"Binarized datasets save to {os.path.join(args.output_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_file", type=str, required=True)
    parser.add_argument("--student_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    # main_myself(args)
    data_change(args)