# thinking_precision_v1 — çalıştırma kılavuzu

Bu not, açık modellerle yapılacak `thinking_precision_v1` deneyinin tam veri
koşusunu çalıştırmak için gereken her şeyi içerir.

## Deney

Altı açık model, Türkçe muhakeme veri setinin tamamında (489 base soru,
257 varyant) aşağıdaki koşullarda çalıştırılır:

| Koşul | Ağırlık | Thinking | Token sınırı |
|---|---|---|---|
| `bf16_thinking_off` | 16 bit bfloat16 | kapalı | 2048 |
| `bf16_thinking_on` | 16 bit bfloat16 | açık | 8192 (thinking dahil) |
| `nf4_thinking_off` | 4 bit NF4 (bitsandbytes, double quant) | kapalı | 2048 |
| `nf4_thinking_on` | 4 bit NF4 | açık | 8192 |

| Script adı | Hugging Face | Revizyon | Koşul |
|---|---|---|---|
| `qwen3-4b` | Qwen/Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` | 4 |
| `gemma-4-e2b-it` | google/gemma-4-E2B-it | `4adf15748de9e1a0097b6274cee9c15836c41c37` | 4 |
| `smollm3-3b` | HuggingFaceTB/SmolLM3-3B | `a07cc9a04f16550a088caea529712d1d335b0ac1` | 4 |
| `trendyol-llm-8b-t1` | Trendyol/Trendyol-LLM-8B-T1 | `1aeda7229465d71662aacd26e6c6e8f167f683a7` | 4 |
| `turkish-gemma-9b-v0.1` | ytu-ce-cosmos/Turkish-Gemma-9b-v0.1 | `1bbe9f19a26a70dc4d0c709e1a816e6a9378a7f5` | 2 (thinking modu yok) |
| `mergen-tr-qwen3.5-9b` | dogukanvzr/Mergen-TR-Qwen3.5-9B | `7bfb8dd628a7c210430253de901af9b0e8f14f62` | 4 |

Ortak ayarlar: greedy decoding (`do_sample=False`), batch boyutu 8, prompt
`open2026_v1` ile birebir aynı (aynı `prompt_sha256`). Bir modelin tüm koşulları
aynı revizyon ve aynı ayarlarla çalışır; model her hassasiyet için bir kez
yüklenir, iki thinking modu aynı ağırlıklarla art arda çalışır.

## Gereksinimler

- bfloat16 destekleyen CUDA GPU (A100, L4, RTX 30xx ve üzeri). T4 desteklemez;
  script en başta durur.
- 8–9B modeller bf16'da yaklaşık 18–19 GB ister. 24 GB ve üzeri önerilir.
- Python ortamı: `transformers==5.21.1` (open2026_v1 ile aynı sürüm).
- Gemma lisanslı modeller için Hugging Face'te lisans onayı ve `hf auth login`.

## 1. Dosyaları fork'a alma

`evaluation-judge-open-models` dalında, repo kök klasöründe:

```bash
git remote add sevda https://github.com/ozadencsevda/turkish-llm-reasoning.git
git fetch sevda
git checkout sevda/main -- \
    scripts/run_benchmark.py \
    scripts/evaluate_benchmark.py \
    data/base/base_questions.csv \
    data/variants/variants.csv
```

`results/raw/` altındaki `open2026_v1` dosyaları etkilenmez; yükleyici deneyleri
`run_label` ile ayırır.

## 2. Ortam

```bash
python -m pip install "transformers==5.21.1" accelerate bitsandbytes pandas huggingface_hub
hf auth login
```

## 3. Veri sürümünü doğrulama

```bash
sha256sum data/base/base_questions.csv data/variants/variants.csv
```

Beklenen:

```
30076d3de0b9381439fc32f57ee215d1817a0310b29b150983ed0f9ea7f8912c  data/base/base_questions.csv
5307c2bbe08891bb57f3a6f7af698656fb2c758de6bdf60ad2d9ddd68bed731a  data/variants/variants.csv
```

Farklıysa durun: puanlama bu hash'leri kontrol eder.

## 4. Koşular

Her model için önce **pilot**, sorun yoksa **tam koşu**. Pilot her kategoriden
bir aileyi (6 base + 18 varyant) tüm koşullarda çalıştırır ve
`results/pilot/<model>/` altına yazar. Kodun bu GPU'da çalıştığını tam koşudan
önce görmek içindir.

```bash
SETTINGS="--batch-size 8 --max-new-tokens 2048 --max-new-tokens-thinking 8192"
LABEL="--run-label thinking_precision_v1"

# Qwen3-4B
python scripts/run_benchmark.py --model qwen3-4b --revision 1cfa9a7208912126459214e8b04321603b3df60c --families-per-category 1 $SETTINGS
python scripts/run_benchmark.py --model qwen3-4b --revision 1cfa9a7208912126459214e8b04321603b3df60c --full $LABEL $SETTINGS

# Gemma 4 E2B Instruct
python scripts/run_benchmark.py --model gemma-4-e2b-it --revision 4adf15748de9e1a0097b6274cee9c15836c41c37 --families-per-category 1 $SETTINGS
python scripts/run_benchmark.py --model gemma-4-e2b-it --revision 4adf15748de9e1a0097b6274cee9c15836c41c37 --full $LABEL $SETTINGS

# SmolLM3-3B
python scripts/run_benchmark.py --model smollm3-3b --revision a07cc9a04f16550a088caea529712d1d335b0ac1 --families-per-category 1 $SETTINGS
python scripts/run_benchmark.py --model smollm3-3b --revision a07cc9a04f16550a088caea529712d1d335b0ac1 --full $LABEL $SETTINGS

# Trendyol LLM 8B T1
python scripts/run_benchmark.py --model trendyol-llm-8b-t1 --revision 1aeda7229465d71662aacd26e6c6e8f167f683a7 --families-per-category 1 $SETTINGS
python scripts/run_benchmark.py --model trendyol-llm-8b-t1 --revision 1aeda7229465d71662aacd26e6c6e8f167f683a7 --full $LABEL $SETTINGS

# Cosmos Turkish Gemma 9B v0.1 (yalnızca thinking kapalı: 2 koşul)
python scripts/run_benchmark.py --model turkish-gemma-9b-v0.1 --revision 1bbe9f19a26a70dc4d0c709e1a816e6a9378a7f5 --families-per-category 1 $SETTINGS
python scripts/run_benchmark.py --model turkish-gemma-9b-v0.1 --revision 1bbe9f19a26a70dc4d0c709e1a816e6a9378a7f5 --full $LABEL $SETTINGS

# Mergen-TR Qwen3.5 9B
python scripts/run_benchmark.py --model mergen-tr-qwen3.5-9b --revision 7bfb8dd628a7c210430253de901af9b0e8f14f62 --families-per-category 1 $SETTINGS
python scripts/run_benchmark.py --model mergen-tr-qwen3.5-9b --revision 7bfb8dd628a7c210430253de901af9b0e8f14f62 --full $LABEL $SETTINGS
```

Pilotun ardından, tam koşuya geçmeden önce pilot sonuçlarını kontrol edin:

```bash
python -c "import json,glob; [print(p.split('/')[-1], 'records=', m['record_count'], 'ok=', m['successful_records'], 'technical_error=', m['technical_error_records'], 'incomplete_thinking=', m['incomplete_thinking_records'], 'json_error=', m['json_parse_error_records'], 'class=', m['model_class'], 'system=', m['system_prompt_mode']) for p in sorted(glob.glob('results/pilot/*/*/*/pilot__*.metadata.json')) for m in [json.load(open(p))]]"
```

Beklenen: her koşul ve veri seti için bir satır (base 6 kayıt, variants 18 kayıt),
`technical_error=0`. `ok` sayısının kayıt sayısına yakın olması beklenir;
çok düşükse (ör. modelin JSON üretmemesi) tam koşuya geçmeden bildirin.

Pilot cevaplarının puanlanabildiğini de kontrol edin (model adı değiştirilerek):

```bash
# Yalnızca cevap kuralları (GPU gerekmez)
python scripts/evaluate_benchmark.py --pilot qwen3-4b --no-judge
# Kurallar + Qwen3-32B hakem (en az 24 GB GPU belleği)
python scripts/evaluate_benchmark.py --pilot qwen3-4b
```

Sonuçlar `results/evaluated/pilot/<model>/` altına yazılır (`summary.csv`,
`rule_summary.csv`, `judge_queue.csv` vb.).

Uzun koşular için terminal kapansa da devam etsin diye örneğin:

```bash
mkdir -p logs
nohup python scripts/run_benchmark.py --model qwen3-4b --revision 1cfa9a7208912126459214e8b04321603b3df60c --full $LABEL $SETTINGS > logs/qwen3-4b_full.log 2>&1 &
```

Pilot çıktısındaki `it/s` değeri tam koşunun süresini tahmin etmeye yarar:
bir model için yaklaşık `koşul sayısı × 746 / (it/s)` saniye.

## 5. Kontrol

```bash
python -c "import json,glob; [print(p.split('/')[-1], 'technical_error=', m['technical_error_records'], 'incomplete_thinking=', m['incomplete_thinking_records'], 'json_error=', m['json_parse_error_records'], 'truncated=', m['truncated_records']) for p in sorted(glob.glob('results/raw/*/full__*__thinking_precision_v1.metadata.json')) for m in [json.load(open(p))]]"
```

- `technical_error` > 0 (ör. bellek hatası): aynı tam koşu komutunu tekrar
  çalıştırın. Tamamlanan kayıtlar atlanır, yalnızca bu kayıtlar yeniden denenir.
- `json_error` ve `incomplete_thinking` modelin kendi çıktısıdır; tekrar denenmez,
  puanlamada cevapsız sayılır. `incomplete_thinking`, thinking 8192 token içinde
  bitmediği için nihai cevap yazılmadığı anlamına gelir; taslak cevap kaydedilmez.

## 6. Puanlama

Tüm tam koşular bittikten sonra:

```bash
python scripts/evaluate_benchmark.py --run-label thinking_precision_v1
```

Script, fork'taki `src/turkish_reasoning` paketini kullanır
(`--evaluation-src` ile başka bir konum verilebilir):

1. `load_generation_results` ile kayıtları CSV'lerle eşleştirir (hash kontrolü dahil).
2. `_deterministic_answer_check` (`conservative_rules_v2`) ile karar verilebilen
   cevapları puanlar.
3. Kalan cevaplı kayıtları Qwen3-32B hakemiyle puanlar (revizyon
   `9216db5781bf21249d130ec9da846c4624c16137`, `judge_p_equivalent >= 0.5` doğru).
4. Cevapsız kayıtları (JSON hatası, yarım thinking) yanlış sayar.

Bu akış `evaluate_open2026_provisional.py` ile aynıdır: `open2026_v1` çıktıları
ve kayıtlı hakem kararlarıyla denendiğinde 3725 kaydın tamamında aynı doğruluk
kararını ve aynı özet doğruluk değerlerini üretir.

Hakem kararları `judge_qwen3_32b.csv` dosyasına 500 kayıtlık parçalar halinde
yazılır; kesilirse aynı komut kaldığı yerden devam eder. Hakem en az 24 GB GPU
belleği ister.

Çıktılar `results/evaluated/thinking_precision_v1/` altında:

| Dosya | İçerik |
|---|---|
| `summary.csv` | Model × koşul × veri seti: doğruluk (%95 bootstrap aralığı), cevaplama oranı, kural/hakem payı, ortalama güven, aşırı güven farkı, ECE, AUROC |
| `paired_thinking.csv` | Aynı soru, thinking kapalı ve açık: tek tarafta doğru sayıları, McNemar (kesin) p, Holm düzeltmesi |
| `paired_precision.csv` | Aynı soru, bf16 ve NF4: aynı tablo |
| `paired_robustness.csv` | Her varyant ve base sorusu: aynı tablo |
| `by_category.csv`, `by_difficulty.csv`, `by_variant_type.csv` | Kırılımlar |
| `records_scored.csv` | Kayıt bazında karar (ham çıktı hariç) |
| `rule_summary.csv`, `judge_queue.csv`, `judge_qwen3_32b.csv` | Kural özeti, hakem kuyruğu, hakem kararları |
| `evaluation_manifest.json` | Değerlendirme kodu commit'i, kural ve hakem sürümleri, kaynak dosyalar ve hash'ler |

Gerekçenin bağlama sadakati (faithfulness) ve hakemin insan etiketleriyle
doğrulanması bu script'in kapsamında değildir.

## Davranış ve güvenlik kontrolleri

- **Devam etme:** koşu kesilirse aynı komut kaldığı yerden devam eder.
  Deney ayarlarından biri (revizyon, token sınırı, batch boyutu, CSV vb.)
  değiştirilirse script durur; farklı GPU veya kütüphane sürümüyle devam
  edilirse uyarır ve kullanılan ortamları metadata'daki `environments`
  listesine ekler.
- **Bellek:** bir batch GPU belleğine sığmazsa script batch'i otomatik ikiye
  bölerek tekrar dener.
- **Thinking kontrolü:** iki thinking modu aynı prompt'u üretiyorsa
  (template `enable_thinking`'i yok sayıyorsa) script durur.
- **Bağlam kontrolü:** prompt ile token sınırı modelin bağlamını aşıyorsa
  script başlamadan durur.
- **System prompt:** template system rolünü desteklemiyorsa (Gemma 2 tabanlı
  Turkish Gemma), system metni kullanıcı mesajının başına eklenir
  (`run_open_models.py` ile aynı yöntem); metadata'da `system_prompt_mode`.

## Çıktılar

```
results/
├── pilot/<model>/<koşul>/<base|variants>/pilot__<model>__<koşul>.json
└── raw/
    ├── base/full__<model>__<koşul>__thinking_precision_v1.json
    ├── base/full__<model>__<koşul>__thinking_precision_v1.metadata.json
    ├── variants/...
    └── <base|variants>/checkpoints/...   (devam etmek için)
```

Kayıt alanları `open2026_v1` ile aynıdır; `turkish_reasoning.evaluation.load_generation_results(root, "thinking_precision_v1")`
çıktıları doğrudan okur. Metadata; model revizyonu, model sınıfı, koşul, token
sınırı, batch boyutu, chat template SHA-256, prompt SHA-256, CSV SHA-256, GPU ve
kütüphane sürümlerini içerir.

## Bilinen sınırlılıklar

- Greedy decoding tekrar üretilebilirlik için seçildi. Qwen3 ve Turkish Gemma T1
  model kartları thinking modunda greedy önermiyor; tekrar döngüleri
  `incomplete_thinking` / `truncated_records` sayılarında görünür.
- Turkish Gemma v0.1'de thinking modu yoktur; thinking karşılaştırmasına girmez.
- Nihai veriyle GPU üzerinde ilk çalıştırma bu pilot adımıdır.
