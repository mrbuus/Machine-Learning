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

| Лаб | Агуулга | Гол үр дүн | Файлууд | Ажилласан орчин | Зарцуулсан хугацаа (хэмжсэн) | Colab |
|---|---|---|---|---|---|---|
| **Lab 1** | Орчны шалгалт (Apple Silicon / MPS) | Python, PyTorch, MPS ажиллаж байгааг шалгасан | [тайлан](Lab/Lab1/TAILAN_lab1_B231910012.md)<br>[check_env.py](Lab/Lab1/check_env.py)<br>[env_report.txt](Lab/Lab1/env_report.txt) | — | — | — |
| **Lab 2** | Perceptron, average perceptron, Pegasos; Titanic; олон ангилал (iris) | Titanic: average perceptron **0.798**; iris OvO **0.933** (өөрийн perceptron) | [CS308_lab2_B231910012.ipynb](Lab/Lab2/CS308_lab2_B231910012.ipynb) | Mac M4 · CPU | 4 сек | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab2/CS308_lab2_B231910012.ipynb) |
| **Lab 3** | Logistic regression (gradient descent), Titanic, PCA (iris, MNIST) | score **0.96** (= sklearn); Titanic тест **0.785**, AUC 0.848 | [CS308_lab3_B231910012.ipynb](Lab/Lab3/CS308_lab3_B231910012.ipynb) | Mac M4 · CPU | 11 сек | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab3/CS308_lab3_B231910012.ipynb) |
| **Lab 2–3** | Moodle-д илгээсэн нэгтгэсэн хувилбар + багшийн заавар | Lab 2, 3-тай ижил | [CS308_lab23_B231910012.ipynb](Lab/Ilgeeh_lab23/CS308_lab23_B231910012.ipynb)<br>[toy_data.tsv](Lab/Ilgeeh_lab23/toy_data.tsv)<br>[багшийн заавар](Lab/CS308_lab_23_udirdamj.ipynb) | Mac M4 · CPU | 11 сек | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Ilgeeh_lab23/CS308_lab23_B231910012.ipynb) |
| **Lab 4** | SVM: Pegasos, kernel (RBF, poly, Laplacian), олон ангилал (one-vs-rest): өөрийн kernel SVM + MNIST, deskew + Virtual SV | өөрийн OvR SVM (3 анги) **0.992**; MNIST тест **99.29%** (71 алдаа) | [svm_lab4_2324.ipynb](Lab/Lab4/svm_lab4_2324.ipynb) | Mac M4 · CPU | 8 мин (SVM 80 сек + Virtual SV OvR 293 сек) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab4/svm_lab4_2324.ipynb) |
| **Lab 5–6** | Мэдрэлийн сүлжээ эхнээс: NumPy → CuPy → PyTorch → hyperparameter tuning | NumPy **0.979**, CuPy 29× хурдан, PyTorch **0.980**, тохируулсан **0.981** | [CS308_lab5_6_B231910012.ipynb](Lab/Lab5-6/CS308_lab5_6_B231910012.ipynb) | Colab **T4** (үр дүн) · Mac M4 | T4: CuPy 5 мс vs NumPy 144 мс · Mac: 1 мин 50 сек | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab5-6/CS308_lab5_6_B231910012.ipynb) |
| **Lab 5–6 (нэмэлт)** | 9000-аас бага параметртэй загвар: жижиг CNN | 3 395 параметр тест 0.9929; **8 450 параметр тест 0.9949** | [CS308_lab5_6_small_cnn_B231910012.ipynb](Lab/Lab5-6/CS308_lab5_6_small_cnn_B231910012.ipynb)<br>[хадгалсан загварууд](Lab/Lab5-6/saved_models/README.md) | Mac M4 · MPS | 2 мин 46 сек + 7.4 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab5-6/CS308_lab5_6_small_cnn_B231910012.ipynb) |
| **Lab 5–6 (MLP)** | Conv-гүй neural network, 9000-аас бага параметр: deskew + 10x10 оролт + elastic augmentation | **8 824 параметр**, тест **0.9897** | [CS308_lab5_6_mlp_B231910012.ipynb](Lab/Lab5-6/CS308_lab5_6_mlp_B231910012.ipynb) | Kaggle · CPU | 42 мин (4 сургалт) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab5-6/CS308_lab5_6_mlp_B231910012.ipynb) |
| **Lab 6–7** | Hyperparameter tuning (validation), F1/AUC, 6-fold CV, confusion matrix | тест **0.981**, AUC 0.9997, CV 0.953 ± 0.005 | [CS308_lab6_7_B231910012.ipynb](Lab/Lab6-7/CS308_lab6_7_B231910012.ipynb) | Mac M4 · MPS | 1 мин 36 сек | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab6-7/CS308_lab6_7_B231910012.ipynb) |
| **Lab 8** | Ensemble: stacking (out-of-fold), bagging, boosting, RandomForest | OOF stacking **0.870**, RandomForest **0.886** | [CS308_lab8_B231910012.ipynb](Lab/Lab8/CS308_lab8_B231910012.ipynb) | Mac M4 · CPU | 10 сек | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab8/CS308_lab8_B231910012.ipynb) |
| **Lab 9–10** | Knowledge distillation: EfficientNet багш → жижиг оюутан, logit-KD, FitNets | багш **0.995**, оюутан 0.985, FitNets **0.9905** | [CS308_lab9_10_B231910012.ipynb](Lab/Lab9-10/CS308_lab9_10_B231910012.ipynb) | Colab **T4** | 51 мин сургалт (багш 29.8 + оюутан 3.4 + KD/FitNets 18.2 мин) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab9-10/CS308_lab9_10_B231910012.ipynb) |
| **Lab 9–10 (BERT KD)** | Knowledge distillation текст дээр: монгол BERT (12 давхарга) багш → 4 давхаргатай оюутан, CE / logit-KD / Patient-KD | багш **0.901**, оюутан CE 0.884, logit-KD **0.889**, Patient-KD **0.889** (macro-F1); 2.9× хурдан | [CS308_lab9_10_bert_B231910012.ipynb](Lab/Lab9-10/CS308_lab9_10_bert_B231910012.ipynb) | Colab **T4** | 19 мин (багш 7.9 + оюутан 3×3.75 мин) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab9-10/CS308_lab9_10_bert_B231910012.ipynb) |
| **Lab 10 / 11** | Transformers: монгол мэдээ ангилал (Eduge, BERT), ablation, алдааны шинжилгээ | TF-IDF 0.890, BERT **0.903**, head+tail **0.912**, ensemble 0.912; жинтэй loss +0.128 | [CS308_lab10_B231910012.ipynb](Lab/Lab10/CS308_lab10_B231910012.ipynb) | Kaggle **T4** | 22 мин (BERT fine-tune 9.1 мин) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab10/CS308_lab10_B231910012.ipynb) |
| **Lab 11–12** | COVID-19 хугацааны цуваа (OWID, Монгол): 12 sklearn загвар, LSTM, Transformer; олон feature + validation-аар тохируулга | Багшийн 70/30 хуваалт дээр: багшийн RandomForest MSE 0.0919 (R² −30.8) → **residual Transformer MSE 0.00026 (R² 0.912)** | [CS308_lab11_12_B231910012.ipynb](Lab/Lab11-12/CS308_lab11_12_B231910012.ipynb) | Kaggle · CPU | 121 мин (tuning 64 мин) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab11-12/CS308_lab11_12_B231910012.ipynb) |
| **Lab 13** | GNN: монгол худал/үнэн мэдээ ангилах | 91 мэдээ: GAT 0.891, GCN 0.926, BERT **0.967** (F1, 5/3 seed); TF-IDF 5-fold 0.935 | [CS308_lab13_B231910012.ipynb](Lab/Lab13/CS308_lab13_B231910012.ipynb)<br>[mn_covid_news_labeled.csv](Lab/Lab13/mn_covid_news_labeled.csv) | Mac M4 · CPU | 5 сек | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab13/CS308_lab13_B231910012.ipynb) |
| **Lab 14** | Q-learning, DQN (CartPole), DQN Atari **Breakout**; Super Mario Bros 32 үе (4 worker + 1 learner, distillation, behavior cloning, DAgger) | Q-learning 500/500; Breakout тест **88.4** оноо (санамсаргүй 1.7); Mario **32/32** үе бүгд (эхний амиар 28; 8-4: 31 эхлэлээс 12) | [CS308_lab14_B231910012.ipynb](Lab/Lab14/CS308_lab14_B231910012.ipynb)<br>[GIF](Lab/Lab14/cartpole_qlearning.gif) | Kaggle **T4** / CPU | **≈ 50 ц 11 мин** нийт: Breakout 107 мин + Mario 9 run 48 ц 24 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab14/CS308_lab14_B231910012.ipynb) |
| **Lab 15** | Super Mario Bros: нэг A2C агент бүх 32 үе дээр (actor-critic) | Kaggle дээр сургаж байна | [CS308_lab15_B231910012.ipynb](Lab/Lab15/CS308_lab15_B231910012.ipynb)<br>[kaggle_mario_a2c.ipynb](Lab/Lab15/kaggle_mario_a2c.ipynb) | Kaggle **T4** / CPU | **≈ 68 ц 32 мин** нийт: A2C 2 сесс 22 ц 13 мин, PPO 4 сесс 40 ц 16 мин, world-1 specialist 6 ц 3 мин | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab15/CS308_lab15_B231910012.ipynb) |
| **Lab 16** | Atari Boxing: 2 агент shared parameter, self-play PPO | Kaggle дээр сургаж байна | [CS308_lab16_B231910012.ipynb](Lab/Lab16/CS308_lab16_B231910012.ipynb) | Kaggle · CPU | сургаж байна | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Lab/Lab16/CS308_lab16_B231910012.ipynb) |

> **Colab дээр ажиллуулахаас өмнө:**
> - **T4 GPU**-тэй лабд: `Runtime` → `Change runtime type` → **T4 GPU**.
> - **Lab 11–12:** `owid-covid-data.csv`-г upload хийнэ; байхгүй бол OWID-ийн GitHub-аас автоматаар татна.
> - **Lab 13:** `mn_covid_news_labeled.csv`-г Colab руу upload хийнэ.
> - **Lab 14–16:** эхлээд `!pip install gymnasium stable-baselines3 imageio` ажиллуулна.
> - Lab 4, Lab 8-ийн sklearn зөвхөн CPU дээр ажилладаг тул GPU сонгох нь тэднийг хурдасгахгүй.

## Тооцооллын орчин ба нийт хугацаа

| Орчин | Тодорхойлолт |
|---|---|
| **Mac** | Apple **M4**, 16 GB RAM, Python 3.12.12, PyTorch 2.15 (**MPS** GPU) |
| **Colab** | NVIDIA **Tesla T4** (16 GB), үнэгүй хувилбар |
| **Kaggle** | 4 CPU, GPU **T4 x2** (долоо хоногт 30 цаг), сесс 12 цаг; урт сургалтуудыг энд ажиллуулсан |

Хугацааг notebook-ийг эхнээс нь дуустал ажиллуулж хэмжсэн (`jupyter nbconvert --execute`). Нийт зарцуулсан тооцооллын хугацаа:

| Ажил | Орчин | Хугацаа |
|---|---|---|
| Лаб 2–8, 11–16, midterm (16 notebook) | Mac M4 | 30 мин 22 сек |
| Лаб 10 (BERT, 12 ablation) | Mac M4 · MPS | 65 мин |
| Бие даалт 2 (DKT, 7 туршилт, 5-fold CV) | Kaggle · CPU | 79 мин |
| Лаб 9–10 (EfficientNet багш, KD, FitNets) | Colab T4 | 51 мин |
| **Нийт** | | **≈ 2 цаг 55 мин** |

Kaggle дээрх урт сургалтууд (run бүрийн хугацааг Kaggle-ийн log-ийн "Successfully ran in … s" мөрөөс нэмсэн, цуцлагдсан run-ыг цуцлагдах хүртэлх хугацаагаар):

| Ажил | Run-ууд | Хугацаа |
|---|---|---|
| Лаб 14 Breakout DQN | 1 run (T4) | 6 425 сек (1 ц 47 мин) |
| Лаб 14 Mario | parallel v1 (цуцлагдсан, 3 ц 11 мин) + v2 31 102 + KL 30 928 + hard 17 133 + 8-4 хайлт 29 446 (CPU) + bc84 9 932 + bc84-cpu 16 480 (CPU) + dagger84 13 419 + dagger84b 14 331 сек | 174 232 сек (**48 ц 24 мин**) |
| Лаб 15 Mario | A2C 39 917 + 40 045; PPO 37 257 + 37 485 + 30 469 + 39 758; world-1 21 784 сек | 246 715 сек (**68 ц 32 мин**) |

## Гол дүгнэлтүүд

| Лаб | Дүгнэлт |
|---|---|
| **Lab 2** | Холих нь perceptron-ийг 0.805 → 0.910 болгосон; average perceptron Titanic дээр хамгийн тогтвортой (0.798). Ижил суурь загвар дээр OvO (0.933) нь OvR (0.844)-ээс сайн: versicolor шулуунаар "бусдаас" салгагдахгүй. |
| **Lab 3** | NumPy-ийн logistic regression sklearn-тэй ижил (0.96); Titanic тест 0.785, AUC 0.848. PCA-аар iris, MNIST (10 000 зураг, 784 хэмжээс)-ийг бага хэмжээст буулгаж дүрсэлсэн. |
| **Lab 4** | Kernel SVM XOR-ийг шийднэ (poly, Laplacian 0.975). Өөрийн one-vs-rest kernel SVM 3 ангид 0.992. MNIST: deskew + RBF + Virtual SV → **99.29%** (71 алдаа). |
| **Lab 5–6** | Багшийн sigmoid + binary CE тохиргоо удаан сурдаг (0.12); softmax CE + He init → 0.979. CuPy NumPy-ээс 29× хурдан. **3 395** параметртэй CNN тест 0.9929, сувгийг нэмж **8 450** параметр болгоод 60k дээр сургахад **0.9949**. Conv-гүй MLP (8 824 параметр) 0.9897 хүрсэн: conv жин зургийн хэмжээнээс хамаардаггүй, `AdaptiveAvgPool` fc-ийн оролтыг 10 болгоно. |
| **Lab 6–7** | Validation-аар сонгосон загвар (lr 0.001, 1024-128) тест 0.9805, AUC 0.9997, 6-fold CV 0.953 ± 0.005; хамгийн их андуурсан хос 5 → 3. |
| **Lab 8** | Багшийн код сургалтын өгөгдөл дээр үнэлж байсныг засав; out-of-fold stacking 0.870, RandomForest 0.886 хамгийн сайн. |
| **Lab 9–10** | Багш 0.9952, суурь оюутан 0.9847; logit-KD 0.9874, FitNets **0.9905** (+0.0058) багшид хамгийн ойр. Нэг seed тул жижиг зөрүүг баталгаатай гэж үзэхгүй. |
| **Lab 9–10 (BERT KD)** | Багш macro-F1 0.901 (Lab 10-ын 0.903-тай ойр). 4 давхаргатай оюутан (54 сая параметр, багшийн тэн хагас) зөвхөн CE-ээр 0.884; багшийн logit-оор 0.889, дунд давхаргын [CLS]-ийг нэмэхэд мөн 0.889 — KD +0.005 өгсөн ч Patient-KD нэмэлт ашиг өгсөнгүй. Оюутан 1.15 ms/мэдээ, багш 3.38 ms (2.9×). TF-IDF 0.891-тэй ойролцоо; нэг seed. |
| **Lab 10** | Монгол BERT 0.9032 > TF-IDF 0.8904; head+tail 0.9121. BERT + TF-IDF ensemble 0.9116 нь head+tail-аас давсангүй. Тэнцвэргүй өгөгдөлд жинтэй loss macro-F1 +0.128. mBERT хамгийн муу, монгол BERT ба XLM-R ойролцоо. Гараар шалгасан алдааны 55% олон сэдэвт → multi-label хэрэгтэй. |
| **Lab 11–12** | Энгийн LSTM/Transformer өчигдрийн утгыг ашиглаж сурдаггүй байсан. Өөрчлөлтийг (Δ) таамагладаг residual загвар болгоход алдаа 100+ дахин буурч, багшийн хуваалт дээр residual Transformer R² 0.912 (багшийн хамгийн сайн −30.8). Persistence хамгийн бага алдаатай хэвээр: өгөгдөл 7 хоногт нэг өөрчлөгддөг. |
| **Lab 13** | UPFD татагдахгүй (404) тул багшийн GNN-ийг монгол мэдээний үгийн граф дээр хэрэглэсэн. GCN (F1 0.926) GAT-аас (0.891) сайн, BERT 0.967. TF-IDF-ийн өндөр дүн нь үнэн/худал мэдээний сэдэв ялгаатайгаас; 91 мэдээ тул тоо тогтворгүй. |
| **Lab 14** | Табулар Q-learning CartPole-д 500; дүрсэн оролттой Atari Breakout-д DQN 1.5M алхамаар 88.4 оноо (санамсаргүй 1.7). CartPole DQN-ийн эцсийн загвар тогтворгүй (93.1). Mario: 8-4-ийн замыг Go-Explore хайлтаар олж demo-оор сургаад, DAgger-ийн 2 үеэр агентын алдааг засахад **32 үеийг бүгдийг** давдаг болсон (эхний амиар 28). Бусад үеийг KL багшаар хамгаалсан тул мартаагүй. 8-4-ийг санамсаргүй эхлэлээс нэг амиар давах нь 31-ээс 12 хэвээр. |
| **Бие даалт 2** | Зохиогчдын файл дээр DKT-LSTM AUC 0.850 (өгүүлэл 0.86). Цэвэр, цаг хугацааны дараалалтай өгөгдөл дээр DKT 0.756, PFA 0.727, BKT 0.724; 5-fold 0.748 ± 0.007. DKT ~20 мянган хариултаас BKT/PFA-г давна. DKT+ хэлбэлзлийг 19%-иар бууруулна. |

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
| **Бие даалт 2** | [Bie_daalt/Bie_daalt2/CS308_BD2_DKT_B231910012.ipynb](Bie_daalt/Bie_daalt2/CS308_BD2_DKT_B231910012.ipynb) | DKT-г PyTorch-оор хэрэгжүүлэх, Marginal/BKT/PFA-тай харьцуулах, 7 туршилт · DKT-LSTM AUC **0.850** / цэвэр өгөгдөлд **0.756** · Kaggle CPU **79 мин** · Шууд demo: [CS308_BD2_demo_B231910012.ipynb](Bie_daalt/Bie_daalt2/CS308_BD2_demo_B231910012.ipynb) · [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrbuus/Machine-Learning/blob/main/Bie_daalt/Bie_daalt2/CS308_BD2_DKT_B231910012.ipynb) |

## Дунд шалгалт (midterm)

| Бодлого | Файл | Үр дүн | Хугацаа (Mac M4) |
|---|---|---|---|
| 1-4 | [1-4.ipynb](midtermB231910012/1-4.ipynb) | MSE forward/backward, тоон gradient шалгалт `True` | 2 сек |
| 2-10 | [2-10.ipynb](midtermB231910012/2-10.ipynb) | EfficientNet-B0 MNIST fine-tune, тест **0.9926** | 8 мин 1 сек |
| 3-3 | [3-3.ipynb](midtermB231910012/3-3.ipynb) | Titanic SVM (GridSearch), тест **0.8212** | 5 сек |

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
