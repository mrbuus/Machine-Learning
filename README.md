# Machine Learning · F.CSM308

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white)](#лабораторийн-ажлууд)

**F.CSM308 Машин сургалт** хичээлийн лаборатори, бие даалт, туршилтууд: NumPy дээр эхнээс бичсэн
загвараас эхлээд SVM, мэдрэлийн сүлжээ, knowledge distillation, transformer, Deep Knowledge Tracing хүртэл.

*Coursework for F.CSM308 Machine Learning — models written from scratch in NumPy, SVMs, neural networks,
knowledge distillation, transformers and Deep Knowledge Tracing. Every notebook opens in Google Colab.*

## Агуулга

```text
Machine-Learning/
├── Lab/                 Лаборатори 1–16 (Jupyter notebook)
├── Bie_daalt/           Бие даалт 1–2: Deep Knowledge Tracing
├── Lecture/             Лекцийн бодлого (LaTeX)
├── Data/                Жижиг өгөгдөл (toy_data.tsv)
├── prompts/             Дахин ашиглах заавар
├── CS308_*_tailbar.html Лаб, лекцийн дэлгэрэнгүй тайлбар (HTML)
├── requirements.txt     Шаардлагатай сангууд
└── Makefile             Git-ийн богино командууд
```

## Лабораторийн ажлууд

| Лаб | Агуулга | Гол үр дүн | Файлууд | Runtime | Хугацаа | Colab |
|---|---|---|---|---|---|---|
| **Lab 1** | Орчны шалгалт (Apple Silicon / MPS) | Python, PyTorch, MPS ажиллаж байгааг шалгасан | [тайлан](Lab/Lab1/TAILAN_lab1_B231910012.md)<br>[check_env.py](Lab/Lab1/check_env.py)<br>[env_report.txt](Lab/Lab1/env_report.txt) | — | — | — |
| **Lab 2** | Perceptron, average perceptron, Pegasos; Titanic; олон ангилал (iris) | Titanic: average perceptron **0.798**; iris OvO **0.933** (өөрийн perceptron) | [CS308_lab2_B231910012.ipynb](Lab/Lab2/CS308_lab2_B231910012.ipynb) | CPU | ~1 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab2/CS308_lab2_B231910012.ipynb) |
| **Lab 3** | Logistic regression (gradient descent), Titanic, PCA (iris, MNIST) | score **0.96** (= sklearn); Titanic тест **0.785**, AUC 0.848 | [CS308_lab3_B231910012.ipynb](Lab/Lab3/CS308_lab3_B231910012.ipynb) | CPU | ~2 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab3/CS308_lab3_B231910012.ipynb) |
| **Lab 2–3** | Moodle-д илгээсэн нэгтгэсэн хувилбар + багшийн заавар | Lab 2, 3-тай ижил | [CS308_lab23_B231910012.ipynb](Lab/Ilgeeh_lab23/CS308_lab23_B231910012.ipynb)<br>[toy_data.tsv](Lab/Ilgeeh_lab23/toy_data.tsv)<br>[багшийн заавар](Lab/CS308_lab_23_udirdamj.ipynb) | CPU | ~2 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Ilgeeh_lab23/CS308_lab23_B231910012.ipynb) |
| **Lab 4** | SVM: Pegasos, kernel (RBF, poly, Laplacian), олон ангилал (one-vs-rest): өөрийн kernel SVM + MNIST, deskew + Virtual SV | өөрийн OvR SVM (3 анги) **0.992**; MNIST тест **99.29%** (71 алдаа) | [svm_lab4_2324.ipynb](Lab/Lab4/svm_lab4_2324.ipynb) | CPU | ~10–35 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab4/svm_lab4_2324.ipynb) |
| **Lab 5–6** | Мэдрэлийн сүлжээ эхнээс: NumPy → CuPy → PyTorch → hyperparameter tuning | NumPy **0.979**, CuPy 29× хурдан, PyTorch **0.980**, тохируулсан **0.981** | [CS308_lab5_6_B231910012.ipynb](Lab/Lab5-6/CS308_lab5_6_B231910012.ipynb) | **T4 GPU** | ~5 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab5-6/CS308_lab5_6_B231910012.ipynb) |
| **Lab 5–6 (нэмэлт)** | 9000-аас бага параметртэй загвар: жижиг CNN | **3 395 параметр**, тест **0.9929** | [CS308_lab5_6_small_cnn_B231910012.ipynb](Lab/Lab5-6/CS308_lab5_6_small_cnn_B231910012.ipynb)<br>[хадгалсан загварууд](Lab/Lab5-6/saved_models/README.md) | CPU / T4 | ~2 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab5-6/CS308_lab5_6_small_cnn_B231910012.ipynb) |
| **Lab 6–7** | Hyperparameter tuning (validation), F1/AUC, 6-fold CV, confusion matrix | тест **0.981**, AUC 0.9997, CV 0.953 ± 0.005 | [CS308_lab6_7_B231910012.ipynb](Lab/Lab6-7/CS308_lab6_7_B231910012.ipynb) | **T4 GPU** | ~5 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab6-7/CS308_lab6_7_B231910012.ipynb) |
| **Lab 8** | Ensemble: stacking (out-of-fold), bagging, boosting, RandomForest | OOF stacking **0.870**, RandomForest **0.886** | [CS308_lab8_B231910012.ipynb](Lab/Lab8/CS308_lab8_B231910012.ipynb) | CPU | ~1 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab8/CS308_lab8_B231910012.ipynb) |
| **Lab 9–10** | Knowledge distillation: EfficientNet багш → жижиг оюутан, logit-KD, FitNets | багш **0.995**, оюутан 0.985, FitNets **0.9905** | [CS308_lab9_10_B231910012.ipynb](Lab/Lab9-10/CS308_lab9_10_B231910012.ipynb) | **T4 GPU** | ~55 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab9-10/CS308_lab9_10_B231910012.ipynb) |
| **Lab 10 / 11** | Transformers: монгол мэдээ ангилал (Eduge, BERT), ablation, алдааны шинжилгээ | TF-IDF 0.890, BERT **0.905**, head+tail **0.911**; жинтэй loss +0.044 | [CS308_lab10_B231910012.ipynb](Lab/Lab10/CS308_lab10_B231910012.ipynb) | **T4 GPU** | ~25 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab10/CS308_lab10_B231910012.ipynb) |
| **Lab 11–12** | COVID-19 хугацааны цуваа (OWID, Монгол): regression → LSTM → Transformer | тест MSE: LSTM 0.088, Transformer **0.079** | [CS308_lab11_12_B231910012.ipynb](Lab/Lab11-12/CS308_lab11_12_B231910012.ipynb) | CPU | ~4 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab11-12/CS308_lab11_12_B231910012.ipynb) |
| **Lab 13** | GNN: монгол худал/үнэн мэдээ ангилах | 91 мэдээ, тест **0.842** | [CS308_lab13_B231910012.ipynb](Lab/Lab13/CS308_lab13_B231910012.ipynb)<br>[mn_covid_news_labeled.csv](Lab/Lab13/mn_covid_news_labeled.csv) | CPU | ~1 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab13/CS308_lab13_B231910012.ipynb) |
| **Lab 14** | Q-learning (CartPole): тоглолтын GIF, 8 орчинтой сургалт | шагнал **500 / 500** | [CS308_lab14_B231910012.ipynb](Lab/Lab14/CS308_lab14_B231910012.ipynb)<br>[GIF](Lab/Lab14/cartpole_qlearning.gif) | CPU | ~1 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab14/CS308_lab14_B231910012.ipynb) |
| **Lab 15** | DQN (stable-baselines3) | шагнал **500 / 500**, сургалт 135 сек | [CS308_lab15_B231910012.ipynb](Lab/Lab15/CS308_lab15_B231910012.ipynb)<br>[GIF](Lab/Lab15/cartpole_dqn.gif) | CPU | ~3 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab15/CS308_lab15_B231910012.ipynb) |
| **Lab 16** | A2C (stable-baselines3, 8 зэрэг орчин) | шагнал **500 / 500**, сургалт 10 сек | [CS308_lab16_B231910012.ipynb](Lab/Lab16/CS308_lab16_B231910012.ipynb)<br>[GIF](Lab/Lab16/cartpole_a2c.gif) | CPU | ~1 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab16/CS308_lab16_B231910012.ipynb) |

> **Colab дээр ажиллуулахаас өмнө:**
> - **T4 GPU**-тэй лабд: `Runtime` → `Change runtime type` → **T4 GPU**.
> - **Lab 11–12:** OWID-ийн `owid-covid-data.csv`-г (хичээлийн Moodle-оос) Colab руу upload хийнэ.
> - **Lab 13:** `mn_covid_news_labeled.csv`-г Colab руу upload хийнэ.
> - **Lab 14–16:** эхлээд `!pip install gymnasium stable-baselines3 imageio` ажиллуулна.
> - Lab 4, Lab 8-ийн sklearn зөвхөн CPU дээр ажилладаг тул GPU сонгох нь тэднийг хурдасгахгүй.

### Нэмэлт тайлбар

| Файл | Агуулга |
|---|---|
| [CS308_tailbar.html](CS308_tailbar.html) | Лаб 1–4 — функц функцээр, үндэслэлтэй |
| [CS308_lab5_10_tailbar.html](CS308_lab5_10_tailbar.html) | **Лаб 5–10** — функц функцээр, «яагаад» товчтой, графикийн хэлбэрийн тайлбартай |
| [CS308_lecture5_tailbar.html](CS308_lecture5_tailbar.html) | Лекц 5 — мэдрэлийн сүлжээ, backpropagation |
| [Lecture/Lecture5_Neural_Networks_daalgavar.tex](Lecture/Lecture5_Neural_Networks_daalgavar.tex) | Лекц 5-ийн бодлогууд LaTeX дээр |

> HTML файлуудыг GitHub дээр шууд үзэх боломжгүй (код харагдана).
> Татаж аваад браузераар нээнэ, эсвэл [htmlpreview](https://htmlpreview.github.io/) ашиглана.

## Бие даалт — Deep Knowledge Tracing (Piech нар, NeurIPS 2015)

| Даалгавар | Файл | Агуулга |
|---|---|---|
| **Бие даалт 1** | [Bie_daalt/Bie_daalt1/BD1_DKT_B231910012.tex](Bie_daalt/Bie_daalt1/BD1_DKT_B231910012.tex) | Өгүүллийн хэлбэртэй онолын тайлан ба өгөгдлийн аудит (2 багана, 4 хуудас). PDF: `latexmk -xelatex` |
| **Бие даалт 2** | [Bie_daalt/Bie_daalt2/CS308_BD2_DKT_B231910012.ipynb](Bie_daalt/Bie_daalt2/CS308_BD2_DKT_B231910012.ipynb) | DKT-г PyTorch-оор хэрэгжүүлэх, Marginal/BKT/PFA-тай харьцуулах, өгөгдлийн хэмжээний туршилт · **T4 GPU** · [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Bie_daalt/Bie_daalt2/CS308_BD2_DKT_B231910012.ipynb) |

## Хурдан эхлүүлэх

**Colab дээр:** дээрх хүснэгтийн **Open in Colab** товч дээр дарна. GPU хэрэгтэй лабд T4 сонгоно.

**Mac дээр:** Python 3.12 дээр шалгасан.

```bash
git clone https://github.com/mrbuus/Machine-Learning.git
cd Machine-Learning
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml-venv --display-name "Machine Learning (.venv)"
```

VS Code эсвэл Jupyter дээр notebook нээгээд kernel-ээ **Machine Learning (.venv)** болгож сонгоно.
`requirements.txt` нь шаардлагатай сангуудын жагсаалт бөгөөд бүх платформд яг ижил хувилбар тогтоосон lock файл биш.

## Ажлын урсгал

Local кодоо Mac дээр засаж, GitHub-д хадгална. GPU шаардлагатай сургалтыг Colab дээр ажиллуулна.

<details>
<summary><b>Өдөр тутмын ажил: Mac ↔ GitHub ↔ Colab</b></summary>

1. Mac дээр ажил эхлэхдээ GitHub Desktop → Fetch origin → Pull origin.
2. VS Code/Jupyter дээр кодоо засаж, жижиг өгөгдлөөр шалгана.
3. GitHub Desktop дээр өөрчлөлтөө шалгаж, тайлбартай Commit → Push origin.
4. Дээрх Open in Colab товчоор notebook нээнэ. GPU хэрэгтэй бол Runtime → Change runtime type → GPU.
5. Colab дээр код/үр дүн өөрчилсөн бол File → Save a copy to GitHub. Ижил branch, notebook-ийн замыг сонгоно.
6. Mac дээр үргэлжлүүлэхээс өмнө дахин Pull хийнэ. Нэг notebook-ийг хоёр газар зэрэг өөрчлөхөөс зайлсхий.

Colab-аас GitHub-д автоматаар синк хийхгүй. Зөвхөн ажиллуулсан бол хадгалах шаардлагагүй; хадгалах код/үр дүн байгаа үед GitHub руу хадгална.

**Терминалын богино командууд**

```bash
make status
make pull
make save MSG="Implement multiclass SVM"
make push
make check
```

`make save` нь ignore-д ороогүй бүх өөрчлөлтийг commit хийнэ. Эхлээд `make status` болон өөрчлөлтөө шалгана. `make pull` нь merge шаардлагатай бол зогсоно.

</details>

<details>
<summary><b>Colab дээр repo-гийн нэмэлт файлууд хэрэгтэй үед</b></summary>

Notebook-ийг GitHub-аас нээхэд repo-ийн бусад файлууд автоматаар татагдахгүй. `Data/toy_data.tsv` зэрэг файл хэрэгтэй бол эхэнд нь:

```python
from pathlib import Path
import subprocess

repo = Path("/content/Machine-Learning")
if not repo.exists():
    subprocess.run(["git", "clone", "https://github.com/mrbuus/Machine-Learning.git", str(repo)], check=True)
%cd /content/Machine-Learning
```

Энэ clone нь GitHub-д байгаа кодыг татна; Colab editor дахь хадгалаагүй өөрчлөлтийг оруулахгүй. Дахин нээсэн runtime-д clone хуучирсан бол ажлаа хадгалаад шинэ runtime эхлүүлнэ.

</details>

<details>
<summary><b>PyTorch төхөөрөмж сонгох</b></summary>

```python
import torch
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)
# Сургалтын batch бүрийг мөн .to(device) хийнэ.
```

sklearn-ийн энгийн SVM нь CPU ашиглана. GPU runtime сонгох нь sklearn кодыг автоматаар CUDA болгохгүй.

</details>

<details>
<summary><b>Урт сургалтын явцыг хадгалах, үргэлжлүүлэх (checkpoint)</b></summary>

Их хэмжээний өгөгдөл эсвэл удаан ажиллах загварыг сургахдаа Colab-ийн ашиглалтын хязгаар, runtime тасрах боломжийг тооцож, сургалтын коддоо **checkpoint тогтмол хадгалах болон түүнээс үргэлжлүүлэх** ажиллагааг оруулна. Ингэснээр сургалт тасарсан үед эхнээс нь дахин сургахгүй, хамгийн сүүлд амжилттай хадгалсан төлөвөөс үргэлжлүүлнэ.

Хадгалах давтамжийг сургалтын хурд болон алдаж болох ажлын хэмжээнд тохируулна. Жишээлбэл, богино epoch-той сургалтад **10 epoch тутам**, харин нэг epoch удаан үргэлжилдэг бол тодорхой тооны batch/step тутам эсвэл **10–15 минут тутам** хадгалж болно. Эдгээр нь жишээ давтамж бөгөөд Colab-ийн тогтсон лимит биш. Runtime тасрахаас өмнө заавал анхааруулна гэж найдалгүй, хадгалалтыг сургалтын явцад автоматаар хийнэ.

- Checkpoint-д загварын жин, optimizer-ийн төлөв, дууссан epoch/step, сургалтын тохиргоо болон үнэлгээний үзүүлэлтүүдийг хадгална. Scheduler, mixed precision эсвэл санамсаргүй түүвэрлэлт ашигласан бол үргэлжлүүлэхэд шаардлагатай тэдгээрийн төлөвийг мөн хадгална.
- **Сүүлийн checkpoint**-ийг сургалтаа үргэлжлүүлэхэд, **validation дээр хамгийн сайн checkpoint**-ийг эцсийн загвараа сонгоход тусад нь ашиглана.
- Checkpoint болон loss/accuracy-ийн түүхийг Google Drive зэрэг runtime-аас тусдаа, тогтвортой хадгалалтад бичнэ. Зөвхөн `/content` дотор хадгалах эсвэл notebook-оо GitHub-д хадгалах нь загварын төлөвийг хамгаалахгүй.
- Урт сургалт эхлүүлэхээс өмнө богино туршилтаар checkpoint хадгалах → ачаалах → үргэлжлүүлэх ажиллагааг шалгана. Шинэ checkpoint бүрэн бичигдтэл өмнөх амжилттай файлыг үлдээнэ.

Энэ ажиллагаа нь сургалтын явц дундаас үргэлжлүүлэхийг дэмждэг алгоритмд хамаарна. `sklearn.svm.SVC` болон `LinearSVC`-ийн `fit()` нь дундаас нь checkpoint-оор үргэлжлүүлэх боломжгүй тул тухайн алгоритмын дэмжлэгийг эхлээд шалгана.

</details>

## Өгөгдөл, үр дүн

- Жижиг өгөгдөл, код, тайлан: GitHub.
- Том dataset, checkpoint: Google Drive эсвэл local; repo-д оруулахгүй.
- Colab runtime-ийн файлууд түр зуурынх. Чухал checkpoint-оо Drive-д хадгална.
- Сурах бичиг, багшийн PDF, ZIP архивууд local дээр үлдэнэ.

## Холбоос

- [Colab + GitHub](https://github.com/googlecolab/colabtools/blob/main/notebooks/colab-github-demo.ipynb)
- [Colab FAQ](https://research.google.com/colaboratory/faq.html)
