<h1 align="center">CardioCoT</h1>
<p align="center">Multimodal Prediction of MACE Recurrence Risk with Hierarchical Chain-of-Thought Reasoning<br>Official implementation</p>

**ICASSP 2026 Oral**: MMSP-L7.1, Multimodal Reasoning and Large Model Applications Oral.

Paper: [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11461484) | [ICASSP 2026 Program](https://www.cmsworkshops.com/ICASSP2026/view_paper.php?PaperNum=13250&bare=1) | [arXiv](https://arxiv.org/abs/2505.19195)

[Models](#step-0-download-required-models) · [Generate CoT](#step-1-generate-hierarchical-chain-of-thought-cot) · [Fine-tuning](#step-2-supervised-fine-tuning-sft-using-hierarchical-cot) · [Multimodal fusion](#step-3-multimodal-fusion-for-mace-recurrence-risk-prediction) · [Citation](#citation)

**Workflow:** Download the required models → generate hierarchical CoT → fine-tune the reasoning model → train the multimodal fusion model.

---

## Step 0: Download Required Models

Please manually download the following pre-trained models from [HuggingFace](https://huggingface.co) or [ModelScope](https://modelscope.cn):

- LLama3.1: 8B and 70B
- HuatuoGPT-o1: 7B and 70B
- InternVL2.5: 8B
- Qwen2-VL: 7B
- Text encoder: T3-base-3B

---

## Step 1: Generate Hierarchical Chain-of-Thought (CoT)

Navigate to the `utils/` directory and run the following command:

```bash
cd utils
python gen_long_hierarchical_cot.py --componet 'radiological_diagnosis'
```

You can change the `--componet` argument to specify different reasoning components introduced in our paper:

- `radiological_diagnosis`
- `complications`
- `MACE_followup`

---

## Step 2: Supervised Fine-Tuning (SFT) using Hierarchical CoT

We use [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for fine-tuning the CardioCoT reasoning model.

The training configuration is provided in `SFT/config.yaml`. Start training with:

```bash
llamafactory-cli train SFT/config.yaml
```

---

## Step 3: Multimodal Fusion for MACE Recurrence Risk Prediction

Use the script below to train the fusion model:

```bash
SEED=46
LOG_NAME=llama3_8b_${SEED}
LOGDIR=runs/${LOG_NAME}
mkdir -p $LOGDIR

python -u main_survival.py > $LOGDIR/log.txt \
  --dataset yourfile.json \
  --optim_lr 1e-4 \
  --optim_name 'adamw' \
  --lrschedule 'cosine_anneal' \
  --reg_weight 1e-5 \
  --batch_size 8 \
  --max_epochs 20 \
  --random_seed $SEED \
  --num_workers 8 \
  --spatial_dim 2 \
  --in_channels 10 \
  --out_channels 4 \
  --model_type 'conv' \
  --logdir $LOG_NAME \
  --model_index -1 \
  --llm_name T5-3B \
  --use_text_inputs \
  --use_lora \
  --text_inputs_keys 'Imaging_Findings' 'cot_d' 'cot_com' 'cot_d_mace'
```

Ensure your dataset is in the correct JSON format and includes all the required text keys.

---


## Contact

For questions or issues, please open an issue on GitHub or contact us directly.

## Citation

If you find **CardioCoT** useful for your research, please cite our paper:

```bibtex
@inproceedings{rui2026cardiocot,
  title={CardioCoT: Multimodal Prediction of MACE Recurrence Risk with Hierarchical Chain-of-Thought Reasoning},
  author={Rui, Shaohao and Su, Haoyang and Xiang, Jinyi and Wu, Lian-Ming and Wang, Xiaosong},
  booktitle={ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year={2026},
  doi={10.1109/ICASSP55912.2026.11461484}
}
```
