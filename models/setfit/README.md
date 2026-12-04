---
tags:
- setfit
- sentence-transformers
- text-classification
- generated_from_setfit_trainer
widget:
- text: Aplikasi ini bisa membantu mempermudah penanganan problem kelistrikan bisa
    bayar tag. listrik, beli token,info pemadaman,lap. gangguan listrik tidak perlu
    datang ke kantor pln
- text: Untuk pasang listrik baru sangat ribet harus ada lembaga di luar dari PLN
    untuk urus sertifikat dan nomor apa lah .sebagai syarat pasang baru . Harusnya
    bisa berpikir lebih luas lagi gmn dengan orang awam dan gak tahu apa2 kasian ...PLN
    sloganya bagus no suap . Tapi harus mengurus dulu di luar dari PLn baru bisa .
    Sangat menyusahkan bagi orang2 kecil/orang awam yang gak ngerti apa2 .
- text: Sangat berguna untuk pelanggan yang sudah pakai metode digital. Saran untuk
    aplikasinya di peringan lagi. Agak sulit bagi pemula yang type HP masih dibawah
    standar (alias tuku HP dengan spek rendah karena terbatas kantong dikalangan masayarakat
    menengah ke bawah)
- text: Aplikasi cukup membantu. Sebelum instal saya sangat berharap mendapatkan informasi
    ketika akan ada pemadaman listrik. Tapi ternyata yg saya dapati adalah; Listrik
    padam dulu, baru notifikasi pemadaman muncul. Ya jadi aneh saja. Kurang membantu.
- text: Layanan pengaduan nya tidak berguna, pemadaman listrik sampai 6 jam pada malam
    hari, saya sangat kesulitan, karena mempunyai anak bayi yang kepanasan, dan menangis
    terus-terusan. Kalo ada pemadaman kira-kira dong. Maximal 2 jam saja. Jangan se
    enak-enak nya aja padamin listrik nya, apk gak guna.
metrics:
- accuracy
pipeline_tag: text-classification
library_name: setfit
inference: true
base_model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
---

# SetFit with sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

This is a [SetFit](https://github.com/huggingface/setfit) model that can be used for Text Classification. This SetFit model uses [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) as the Sentence Transformer embedding model. A [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) instance is used for classification.

The model has been trained using an efficient few-shot learning technique that involves:

1. Fine-tuning a [Sentence Transformer](https://www.sbert.net) with contrastive learning.
2. Training a classification head with features from the fine-tuned Sentence Transformer.

## Model Details

### Model Description
- **Model Type:** SetFit
- **Sentence Transformer body:** [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- **Classification head:** a [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) instance
- **Maximum Sequence Length:** 128 tokens
- **Number of Classes:** 3 classes
<!-- - **Training Dataset:** [Unknown](https://huggingface.co/datasets/unknown) -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Repository:** [SetFit on GitHub](https://github.com/huggingface/setfit)
- **Paper:** [Efficient Few-Shot Learning Without Prompts](https://arxiv.org/abs/2209.11055)
- **Blogpost:** [SetFit: Efficient Few-Shot Learning Without Prompts](https://huggingface.co/blog/setfit)

### Model Labels
| Label   | Examples                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
|:--------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| positif | <ul><li>'Aplikasi PLN Mobile sangat membantu saya untuk melakukan transaksi. Dari mulai pembayaran tagihan, cacat meter mandiri dll. Terimakasih PLN sudah menghadirkan aplikasi yang sangat berguna dan memudahkan pelanggan. PLN JAYA JAYA JAYAAAA'</li><li>'Trimakasih PLN mobile aplikasinya sangat membantu dan sangat manfa. At semoga kedepan nya semakin maju dan nyaman 🙏🙏'</li><li>'aplikasinya sangat bermanfaat.pengaduan saya mengenai terjadinya mati listrik beberapa rumah di kompleks saya,ada beberapa yang hidup,saya hub call centre,pengaduan saya di respon,dan saya bisa memantau proses pengerjaan melalui aplikasi ini.dan saya dihubungi oleh ranting terdekat.call center dan aplikasi ini sangat b ermanfaat.terima kasih'</li></ul>                               |
| negatif | <ul><li>'Udah bayar tapi keterangannya menunggu pembayaran mulu, ngubungin cs udah lama nungguin dan on terus malah udah ngirim keluhan dan centang tapi katanya ga aktif. Emang jelek ni app'</li><li>'Tiga bintang dulu baru coba, di aplikasi sudah terintegrasi ke linkaja, mau ku aktifkan kok tidak bisa, dengan balasan "nomer sudah terdaftar silahkan masukkan nomer lain" Lah bagaimana ini team suport? Kan tinggal di koneksi kan ke linkaja nmr saya, knp harus pake nmr lain... "Sudah terkondisikan" *5 buat PLN Mobile, great servis..'</li><li>'Kasih 1 bintang dulu soalnya saya kecewa pas aplikasi di update di menu pengaduan masalah meter listrik tidak bisa diakses atau data kosong.'</li></ul>                                                                       |
| netral  | <ul><li>'Aplikasinya sangat membantu. Tiap kali di input tokennya gagal terus, padahal udah bener nomor tokennya. Baru aja di minta pengaduan, gak cukup 1 jam langsung di respon. Akhirnya bisa di input token yg di beli tadi. PLN MOBILE MEMANG JOSSS 👍👍👍'</li><li>'aplikasi sangat membantu dalam pembayaran pln dan untuk mengecek sisa token.. hanya untuk pengaduan jika mengalami kendala itu lama prosesnya. trimakasih'</li><li>'Harusnya setiap pengaduan gangguan.. penyelesaian nya di aplikasi bisa diberi bintang dan catatan seperti dulu agar pln pusat tau kinerja karyawan nya di lapangan dan penyelewengan apa yang sering terjadi di lapangan, Maaf saya turunin bintangnya karna dalam layanan pengaduan menurut saya lebih sempurna format yang sebelumnya.'</li></ul> |

## Uses

### Direct Use for Inference

First install the SetFit library:

```bash
pip install setfit
```

Then you can load this model and run inference.

```python
from setfit import SetFitModel

# Download from the 🤗 Hub
model = SetFitModel.from_pretrained("setfit_model_id")
# Run inference
preds = model("Aplikasi ini bisa membantu mempermudah penanganan problem kelistrikan bisa bayar tag. listrik, beli token,info pemadaman,lap. gangguan listrik tidak perlu datang ke kantor pln")
```

<!--
### Downstream Use

*List how someone could finetune this model on their own dataset.*
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Set Metrics
| Training set | Min | Median  | Max |
|:-------------|:----|:--------|:----|
| Word count   | 9   | 32.7588 | 81  |

| Label   | Training Sample Count |
|:--------|:----------------------|
| negatif | 325                   |
| netral  | 91                    |
| positif | 434                   |

### Training Hyperparameters
- batch_size: (16, 2)
- num_epochs: (1, 8)
- max_steps: -1
- sampling_strategy: oversampling
- num_iterations: 10
- body_learning_rate: (2e-05, 2e-05)
- head_learning_rate: 0.01
- loss: CosineSimilarityLoss
- distance_metric: cosine_distance
- margin: 0.25
- end_to_end: False
- use_amp: False
- warmup_proportion: 0.1
- l2_weight: 0.01
- seed: 142
- eval_max_steps: -1
- load_best_model_at_end: False

### Training Results
| Epoch  | Step | Training Loss | Validation Loss |
|:------:|:----:|:-------------:|:---------------:|
| 0.0009 | 1    | 0.2796        | -               |
| 0.0470 | 50   | 0.2151        | -               |
| 0.0941 | 100  | 0.1468        | -               |
| 0.1411 | 150  | 0.1206        | -               |
| 0.1881 | 200  | 0.0885        | -               |
| 0.2352 | 250  | 0.0890        | -               |
| 0.2822 | 300  | 0.0804        | -               |
| 0.3293 | 350  | 0.0589        | -               |
| 0.3763 | 400  | 0.0578        | -               |
| 0.4233 | 450  | 0.0525        | -               |
| 0.4704 | 500  | 0.0446        | -               |
| 0.5174 | 550  | 0.0401        | -               |
| 0.5644 | 600  | 0.0340        | -               |
| 0.6115 | 650  | 0.0270        | -               |
| 0.6585 | 700  | 0.0254        | -               |
| 0.7056 | 750  | 0.0204        | -               |
| 0.7526 | 800  | 0.0193        | -               |
| 0.7996 | 850  | 0.0107        | -               |
| 0.8467 | 900  | 0.0134        | -               |
| 0.8937 | 950  | 0.0125        | -               |
| 0.9407 | 1000 | 0.0106        | -               |
| 0.9878 | 1050 | 0.0062        | -               |

### Framework Versions
- Python: 3.13.16
- SetFit: 1.2.0
- Sentence Transformers: 6.3.0
- Transformers: 5.22.1
- PyTorch: 2.14.1+cu130
- Datasets: 5.2.0
- Tokenizers: 0.23.3

## Citation

### BibTeX
```bibtex
@article{https://doi.org/10.48550/arxiv.2209.11055,
    doi = {10.48550/ARXIV.2209.11055},
    url = {https://arxiv.org/abs/2209.11055},
    author = {Tunstall, Lewis and Reimers, Nils and Jo, Unso Eun Seo and Bates, Luke and Korat, Daniel and Wasserblat, Moshe and Pereg, Oren},
    keywords = {Computation and Language (cs.CL), FOS: Computer and information sciences, FOS: Computer and information sciences},
    title = {Efficient Few-Shot Learning Without Prompts},
    publisher = {arXiv},
    year = {2022},
    copyright = {Creative Commons Attribution 4.0 International}
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->