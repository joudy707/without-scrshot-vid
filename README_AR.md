# بحث الكلمات بالواقع المعزز (AR Word Search) — طريقة التشغيل

[English](README.md)

مشروع رؤية حاسوبية كلاسيكي للبحث عن الكلمات بالواقع المعزز (AR): يكشف شبكة
حروف مطبوعة، يسوّيها (Perspective Warp)، يقرأ الحروف، يجد الكلمات، ويتتبّع
الورقة في الفيديو المباشر.

## هيكل المشروع

```text
AI_LOG.md        AI assistance log
ar_wordsearch/   main application (python -m ar_wordsearch)
bonus/           B1 Arabic + B2 free-path extension (python -m bonus)
t6_scratch/      T6 NumPy-only implementation (python -m t6_scratch)
tests/           unit tests + tracker diagnostics (tracker_compare.py,
                 tracker_conditions.py, tracker_regression.py, formerly t44/t45),
                 bonus/ and t6/ subfolders, fixtures/ (frozen baselines)
experiments/     T1-T5 experiment scripts
data/words/      word lists (words_10.txt, words_8.txt, words_16.txt, absent_1/2.txt)
data/photos/     curated input photos (snap_*.png, rej*.png); raw/ = extras
data/truth/      ground-truth grids
snapshots/       runtime output of the `s` key only
results/         T1/ T2/ T3/ T4/ T5/ final outputs, bonus/, t6/, archive/ (old runs)
docs/            course brief, bonus reports, T6 theory, T4.5 diagnosis/fix report
```

### الوحدات الرئيسية

| الملفات | الدور |
|---|---|
| `ar_wordsearch/app.py` | واجهة CLI + حلقة التشغيل المباشر (المفاتيح `q`/`Esc`، `Space`، `s`، `r`، `d`)، وHUD |
| `ar_wordsearch/pipeline.py` | آلة الحالات الخمس `SEARCH → LOCK → READ → TRACK → LOST`، التصويت الزمني، إخفاء الإغفال |
| `ar_wordsearch/grid.py` | كشف الشبكة + الرفض، ترتيب الزوايا، التسوية المنظورية (`H`/`Hinv`)، مراكز الخلايا/الجيران |
| `ar_wordsearch/reader.py` | قارئ حروف بمطابقة القوالب (أفضل 3 مرشّحين + ثقة)، ‏`templates.npz` |
| `ar_wordsearch/search.py` | البحث بالاتجاهات الثمانية، البحث المتسامح، اختيار الاتجاه بعدد الكلمات الموجودة |
| `ar_wordsearch/tracker.py` | تتبّع الـ homography بـ Lucas–Kanade + RANSAC، رفض الدعم/عدم يقين الزوايا |
| `ar_wordsearch/preprocess.py` | تصغير الحجم للكشف، تنظيف الصورة، الثنائية (binarization) |
| `ar_wordsearch/overlay.py`، ‏`timing.py`، ‏`video_source.py` | طبقة خطوط AR + شريط الحالة؛ عدّاد FPS/أزمنة المراحل؛ واجهة مصدر واحدة (كاميرا / فيديو / مجلد صور) |
| `bonus/arabic/` | عربية B1: تقسيم الجسم/النقاط، المصنّف ثنائي الخطوة، الأبجدية، محمّل كلمات UTF-8، منشئ قوالب دون اتصال |
| `bonus/free_path/` | محرّك المسار الحر B2: ‏Trie بادئات + بحث بالتراجع (backtracking) |
| `bonus/adapters/pipeline_adapter.py` | فئة `BonusPipeline` المشتقة من خط المعالجة الأساسي (دمج الـ bonus دون تغيير سلوك الأساسي) |
| `bonus/visualization/`، ‏`bonus/diagnostics.py`، ‏`bonus/app.py` | طبقات المسار الحر/المستقيم + شريط حالة عربي (Pillow)؛ حزمة تشخيص المفتاح `g`؛ واجهة CLI للـ bonus |
| `t6_scratch/` | وحدات T6 من الصفر بـ NumPy: ‏`homography.py` ‏(DLT/RANSAC)، ‏`warp.py`، ‏`morphology.py`، ‏`components.py`، ‏`template_match.py` ‏(NCC)، ‏`reader.py` |

## 1. الإعداد

المتطلبات: Python 3.10 أو أحدث (تم الاختبار مع Python 3.13.1)، وOpenCV، وNumPy.

### Linux (bash)

تنزيل المشروع (clone)، ثم إنشاء بيئة افتراضية وتثبيت التبعيات:

```bash
git clone https://github.com/joudy707/without-scrshot-vid.git
cd without-scrshot-vid

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

شغّل التطبيق والاختبارات بالبيئة المفعّلة (باستخدام الشرطات المائلة `/`):

```bash
python -m ar_wordsearch --source 0 --words data/words/words_10.txt --mirror
python tests/test_reader.py
python tests/test_search.py
python tests/test_grid.py
python tests/test_tracker.py
python tests/test_occlusion.py
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

في كل ما يلي تظهر الأوامر بصيغة PowerShell؛ على Linux استخدم `python`
المفعّل والشرطات المائلة `/` (مثال: `data/words/words_10.txt`).

تتضمن المشروع أصلًا قوالب الحروف في `ar_wordsearch/templates.npz`.
إعادة بنائها بواسطة `experiments\make_templates.py` اختيارية وتحتاج Pillow
وخطوط TTF (غير مطلوبة للتشغيل العادي).

تبعيات اختيارية خاصة بالـ bonus فقط (ليست في `requirements.txt` الذي يبقى
خفيفًا للتطبيق الأساسي): ‏Pillow مطلوبة لشريط حالة العربية في الـ bonus
وللعروض التوضيحية وتوليد القوالب؛ و`matplotlib` و`fonttools` تُستعملان فقط
في سكربتات تقييم الـ bonus. للتثبيت: ‏`python -m pip install pillow`
(أضف `matplotlib fonttools` لسكربتات التقييم).

## 2. تشغيل التطبيق الرئيسي

كاميرا ويب مباشرة (الكاميرا `0`، قائمة كلمات 10×10، صورة كاميرا معكوسة):

```powershell
.venv\Scripts\python.exe -m ar_wordsearch --source 0 --words data\words\words_10.txt --mirror
```

مصادر أخرى:

```powershell
# فيديو محفوظ
.venv\Scripts\python.exe -m ar_wordsearch --source video.mp4 --words data\words\words_10.txt

# مجلد صور
.venv\Scripts\python.exe -m ar_wordsearch --source data\photos --words data\words\words_10.txt
```

الخيارات:

| الخيار | المعنى |
| --- | --- |
| `--source` | رقم الكاميرا (`0`)، أو ملف فيديو (`video.mp4`)، أو مجلد صور |
| `--words` | ملف قائمة الكلمات، كلمة واحدة في كل سطر |
| `--mirror` | عكس الصورة أفقيًا (لكاميرات الويب التي تعكس الصورة) |
| `--snap-dir` | المجلد الذي تُحفظ فيه لقطات المفتاح `s` (الافتراضي: `snapshots`) |

قوائم الكلمات لأحجام الورق الثلاثة:

| الورق | قائمة الكلمات | معرّفات اللقطات |
| --- | --- | --- |
| 10×10 | `data\words\words_10.txt` | `1798049985198`، `1798050037411`، `1798050068854`، `1798052797032` |
| 8×8 | `data\words\words_8.txt` | `1798052317974`، `1798052388680`، `1798052421109`، `1798052751155` |
| 16×16 | `data\words\words_16.txt` | `1798052556981`، `1798052645810` |

‏`data\words\absent_1.txt` و`absent_2.txt` هما قائمتا الكلمات الغائبة
المستعملتان في اختبار البحث المتسامح (Tolerant Search) ضمن T3.

المفاتيح أثناء فتح النافذة:

| المفتاح | الإجراء |
| --- | --- |
| `q` /‏ `Esc` | إنهاء |
| `Space` | إيقاف مؤقت / استئناف |
| `s` | حفظ لقطة في `snapshots\snap_<timestamp>.png` |
| `r` | إعادة ضبط التتبّع/القراءة |
| `d` | تبديل طبقة التصحيح (debug) ‏(الحالة، الرباعي، الخلايا المخفية) |

تعرض واجهة HUD عدد الإطارات (FPS)، وأزمنة كل مرحلة، والحالة الحالية،
وشريط حالة الكلمات.

## 3. التجارب

تكتب التجارب مخرجاتها المولّدة إلى جذر `results\` أولًا؛ انقل الملفات بعد
ذلك إلى مجلد `results\T1` …‏ `results\T5` المطابق. أما اختبار الرفض (T2)
فيكتب مباشرة داخل `results\T2\`.

### T1 — المعالجة المسبقة والمرشّحات

```powershell
.venv\Scripts\python.exe experiments\t1_filters.py results\T2\t2_warp_snap_1798050037411.png data\truth\truth.txt
```

يختبر مرشّحات Gaussian وMedian وBilateral على ضجيج اصطناعي وتمويه حركي،
إضافة إلى مقارنة عتبة Otsu بالعتبة التكيفية تحت إضاءة غير متجانسة.

- يكتب: `results\t1_filters.csv` + صور مرشّحة في `results\` (نسخ منظمة في `results\T1\`)
- استعمل تسوية (warp) مسطّحة من `results\T2\` مع ملف الحقيقة الخاص بها
  لعمود دقة الحروف. اللقطة الخام تصلح لـ PSNR/الزمن، لكن عمود دقة الحروف
  يبقى فارغًا.

### T2 — كشف الشبكة والرفض والخلايا والإسقاطات

**تشغيل الكشف على الصور** (يُنتج التسويات المستعملة في T3):

```powershell
.venv\Scripts\python.exe experiments\t2_demo.py data\photos
```

أو على ملفات محدّدة:

```powershell
.venv\Scripts\python.exe experiments\t2_demo.py data\photos\snap_1798050037411.png data\photos\snap_1798052388680.png data\photos\snap_1798052645810.png
```

- يكتب: `results\T2\t2_results.csv` (بما فيه عمودا `H` و`Hinv`)،
  و`results\T2\t2_overlay_*.png`، و`results\T2\t2_warp_*.png`.

**اختبار الرفض** (صور بلا شبكة يجب أن تُرجع «لا توجد شبكة»):

```powershell
.venv\Scripts\python.exe experiments\t2_rejection.py
```

- افتراضيًا يشغّل `data\photos\rej*` (صور سلبية) + 3 لقطات تحكّم إيجابية حقيقية.
- يكتب: `results\T2\t2_rejection_results.csv` و`results\T2\t2_rejection_*.png`.
- أعلام اختيارية: `--synthetic`، `--no-real`، `--no-controls`، أو مرّر صورك/
  مجلداتك (أي صورة تمرَّر مباشرة يُتوقّع أن تكون بلا شبكة).

**مراكز الخلايا / الجيران:**

```powershell
.venv\Scripts\python.exe experiments\t2_cells.py data\photos\snap_1798049985198.png
```

- يكتب: `results\t2_cells_<name>.png`.

**ملف إسقاط الحبر (Ink Projection):**

```powershell
.venv\Scripts\python.exe experiments\t2_projection.py results\T2\t2_warp_snap_1798049985198.png
```

- يكتب: `results\t2_projection_t2_warp_snap_1798049985198.png`.

### T3 — قراءة الحروف والبحث والاتجاه والبحث المتسامح

شغّل T2 أولًا حتى توجد `results\T2\t2_warp_*.png`.

جميع سكربتات T3 تكتب إلى جذر `results\` أولًا؛ بعد التشغيل انقل ملفات
`t3_*` إلى `results\T3\`.

**التقرير الرئيسي لـ T3** (مصفوفة الارتباك، تحليل الأخطاء، مقارنة الثقوب، جدول المرشّحات):

```powershell
.venv\Scripts\python.exe experiments\t3_report.py
```

- يكتب في `results\`: ‏`t3_confusion.csv`، ‏`t3_confusion.png`، ‏`t3_errors.png`،
  ‏`t3_error_analysis.csv`، ‏`t3_error_analysis.md`،
  ‏`t3_holes_compare.csv`، ‏`t3_filters.csv`.

**تقييم القارئ مع الاتجاه التلقائي:**

```powershell
.venv\Scripts\python.exe experiments\t3_eval.py
```

- يكتب: `results\t3_eval.csv` (لكل صورة، مع/دون ثقوب).

**اختبار الاتجاه + اختبار الحروف الغامضة:**

```powershell
.venv\Scripts\python.exe experiments\t3_orientation.py
```

- يكتب في `results\`: ‏`t3_orientation.csv`، ‏`t3_orientation_ambiguous.csv`،
  ‏`t3_orientation_ambiguous.png`، ‏`t3_orientation.md`.
- لتشغيل تسويات محدّدة مع قائمة كلمات واحدة:
  `.venv\Scripts\python.exe experiments\t3_orientation.py results\T2\t2_warp_snap_1798050037411.png --words data\words\words_10.txt`

**اختبار الإيجابيات الكاذبة للبحث المتسامح:**

```powershell
.venv\Scripts\python.exe experiments\t3_tolerant_fp.py
```

- يكتب في `results\`: ‏`t3_tolerant_fp.csv`، ‏`t3_tolerant_summary.csv`، ‏`t3_tolerant_cases.csv`.

**عرض بصري للقارئ:**

```powershell
.venv\Scripts\python.exe experiments\t3_reader_demo.py data\photos\snap_1798052645810.png
```

- يكتب: `results\t3_reader_snap_1798052645810.png` و`.txt` في جذر `results\`
  (انقلهما إلى `results\T3\` بعد ذلك).

**الخلايا منخفضة الثقة:**

```powershell
.venv\Scripts\python.exe experiments\t3_lowconf.py results\T2\t2_warp_snap_1798052645810.png data\truth\truth_16.txt
```

- يكتب: `results\t3_lowconf_<warp-name>.png` في جذر `results\`
  (انقله إلى `results\T3\` بعد ذلك).

### T4 — التتبّع والحدود والأداء

**أصغر حجم خلية مقروء + الميل + حدود التتبّع:**

```powershell
.venv\Scripts\python.exe experiments\t4_limits.py data\photos\snap_1798050037411.png data\truth\truth.txt
```

- يجب أن تُظهر اللقطة شبكة مستقيمة، وأن يطابق ملف الحقيقة حجم تلك الشبكة.
- يكتب: `results\t4_limits.csv` (أمثلة منظمة في `results\T4\`).

**قياسات خط المعالجة على فيديو:**

```powershell
.venv\Scripts\python.exe experiments\t4_measure.py video.mp4 data\words\words_10.txt
```

- يطبع نسبة الإطارات التي شغّلت الكشف الكامل، ونسب الحالات، والوسيط ms/FPS.
- يكتب: `results\t4_measure.json` (نسخة منظمة في `results\T4\`).

**عرض المتتبّع (كاميرا مباشرة أو فيديو):**

```powershell
.venv\Scripts\python.exe experiments\t4_track.py 0
.venv\Scripts\python.exe experiments\t4_track.py video.mp4
```

- يفتح نافذة المتتبّع؛ ‏`q`/‏`Esc` للإنهاء. يطبع عدد الإطارات، والكشوف
  الكاملة، والوسيط ms.

### T5 — خطأ إعادة الإسقاط

```powershell
.venv\Scripts\python.exe experiments\t5_reproj.py video.mp4 data\words\words_10.txt
```

- كل إطار متتبَّع عاشر يقارن زوايا التتبّع بكشف شبكة جديد.
- يكتب: `results\t5_reproj.json` (نسخة منظمة في `results\T5\`).

### T6 — تنفيذ مستقل من الصفر بـ NumPy فقط

T6 هو التنفيذ الاختياري المستقل الذي يستعمل NumPy فقط في الـ homography
والتسوية (warping) والمورفولوجيا والمكوّنات المتصلة ومطابقة القوالب والقارئ.

**التطبيق المباشر:**

```powershell
# كاميرا ويب
.venv\Scripts\python.exe -m t6_scratch --source 0 --words data\words\words_10.txt --mirror

# فيديو محفوظ
.venv\Scripts\python.exe -m t6_scratch --source video.mp4 --words data\words\words_10.txt
```

- المفاتيح نفسها في التطبيق الرئيسي: ‏`q`/‏`Esc`، ‏`Space`، ‏`s`، ‏`r`، ‏`d`.
- قارئ T6 بطيء (نحو 1.5–3 ثوانٍ لقراءة شبكة) ولا يعيد القراءة إلا عند
  تحرّك الورقة.
- يحفظ آخر نتيجة قراءة في `results\t6\t6_live.json`.

**اختبارات T6 (مقارنة وحدات الـ scratch بـ OpenCV/القارئ الرئيسي):**

```powershell
.venv\Scripts\python.exe tests\t6\run_t6_tests.py
```

- يكتب: `results\t6\t6_results.json`، ‏`t6_results.csv`، ‏`t6_report.md`.
- رمز الخروج `0` عند عدم وجود فشل (التحذيرات مسموحة)، و`1` عدا ذلك.

### الـ Bonus — ‏B1 حروف عربية + B2 كلمات بالمسار الحر

يضيف امتداد الـ bonus (`python -m bonus`) مهمتين اختياريتين فوق خط المعالجة
الأساسي. التعرف والتتبّع يعملان دائمًا على الإطار غير المعكوس؛ و`--mirror`
يعكس العرض فقط.

- **B2 بالمسار الحر (`bonus/free_path/`)**: الكلمات قد تنعطف كألغاز وصلة —
  كل حرف تالٍ هو أيٌّ من الجيران الثمانية، دون إعادة استعمال خلية. قصّ
  بالبادئات (Trie) + بحث بالتراجع (افتراضيًا شامل؛ الوضع المحدود يُبلّغ
  `truncated=True`). تُرسم النتائج كخطوط متعددة عبر مراكز الخلايا مع أسهم
  وبدايات/نهايات مرقّمة؛ اضغط `n` للتنقل بين المسارات البديلة، والخلايا
  المغطاة تُخفى.
- **B1 العربية (`bonus/arabic/`)**: الحروف العربية المنعزلة الـ**28** كلها
  (`ابتثجحخدذرزسشصضطظعغفقكلمنهوي`)، قوائم كلمات UTF-8/UTF-8-BOM بالترتيب
  المنطقي اليونيكود، بحث بالاتجاهات الثمانية (بما فيها RTL). تعرف كلاسيكي
  برؤية حاسوبية على خطوتين: تقسيم حافظ للنقاط (الجسم مقابل النقاط، استعادة
  النقاط الخافتة، موضع الحبر فوق/تحت الجسم) ← مطابقة قوالب الجسم متعددة
  الخطوط (280 قالبًا من 10 خطوط نظام؛ لا تُوزّع أي ملفات خط) ← حسم بالنقاط/
  الثقوب/نسبة العرض مع أفضل 3 مرشّحين. كل وقوع مستقيم يُرسم مستقلًا
  (متقطع عند الشك)، مع شريط حالة عربي مرسوم بـ Pillow.
- **المدمج (`arabic-free-path`)**: تعرف عربي + بحث بالمسار الحر معًا.
- اضغط `g` أثناء تشغيل الـ bonus لحفظ حزمة تشخيص (إطار خام، شبكة مسوّاة،
  قصات خلايا، تقسيم جسم/نقاط، JSON المصفوفة المصوّت عليها) في `--diag-dir`.

أوامر تشغيل الأوضاع (PowerShell معروض؛ على Linux استعمل `python` المفعّل مع `/`):

```powershell
# ‏B2 بالمسار الحر (إنجليزي)
.venv\Scripts\python.exe -m bonus --mode free-path --source 0 --words bonus\data\words_free_path.txt

# ‏B1 عربي
.venv\Scripts\python.exe -m bonus --mode arabic --source 0 --words bonus\data\words_ar.txt

# ‏B1+B2 مدمج
.venv\Scripts\python.exe -m bonus --mode arabic-free-path --source 0 --words bonus\data\words_ar_free_path.txt
```

خيارات الـ bonus: ‏`--mode` (إلزامي: ‏`free-path` |‏ `arabic` |‏ `arabic-free-path`)،
‏`--words` (إلزامي، UTF-8)، ‏`--source` (رقم كاميرا / فيديو / صورة / مجلد)،
‏`--mirror` (للعرض فقط)، ‏`--snap-dir` (الافتراضي `results\bonus\snapshots`)،
‏`--diag-dir` (الافتراضي `results\bonus`)، ‏`--save-diag` (مع `--single-image`)،
‏`--single-image`، ‏`--save-out FILE`، ‏`--cycle N` (تقدّم بدائل B2 مسبقًا)،
‏`--debug` (بدء التشغيل مع طبقة التصحيح مفعّلة).

مفاتيح الـ bonus: ‏`q`/‏`Esc` للإنهاء، ‏`Space` إيقاف/استئناف، `s` حفظ لقطة
خام، ‏`g` حزمة تشخيص، `r` إعادة ضبط (بما فيها فهارس مسارات B2)، `d` طبقة
التصحيح، ‏`n` التنقل بين المسارات البديلة (وضعا المسار الحر).

تحقق بصورة واحدة (دون كاميرا):

```powershell
.venv\Scripts\python.exe -m bonus --mode free-path --single-image --source bonus\demos\scene_b2_tilted.png --words bonus\data\words_free_path.txt --save-out results\bonus\verify_b2_scene_path1.png
.venv\Scripts\python.exe -m bonus --mode arabic --single-image --source bonus\demos\scene_b1_tilted.png --words bonus\data\words_ar.txt --save-out results\bonus\verify_b1_p09.png
```

عروض توضيحية قابلة للطباعة (اطبع بمقياس 100% على A4 أبيض، أو اعرض بوضوح عالٍ دون وهج):

| الوضع | اللغز | قائمة الكلمات | الحقيقة الأرضية |
|---|---|---|---|
| B2 مسار حر | `bonus\demos\puzzle_b2_free_path.png` | `bonus\data\words_free_path.txt` | `bonus\data\truth_free_path.json` |
| B1 عربي | `bonus\demos\puzzle_b1_arabic.png` | `bonus\data\words_ar.txt` | `bonus\data\truth_ar.json` |
| B1+B2 | `bonus\demos\puzzle_b1_b2_arabic_free_path.png` | `bonus\data\words_ar_free_path.txt` | `bonus\data\truth_ar_free_path.json` |

المشاهد الاصطناعية المائلة في `bonus\demos\scene_*.png`؛ قوائم الكلمات/
الحقائق تبقى في `bonus\data\` والقوالب في
`bonus\templates\arabic_templates.npz` (محمّلة من حزمة الـ bonus نفسها).
أعد بناء القوالب/العروض دون اتصال (تحتاج Pillow وخطوط نظام):

```powershell
.venv\Scripts\python.exe bonus\arabic\make_templates.py
.venv\Scripts\python.exe bonus\experiments\make_demos.py
```

تجارب الـ bonus (المخرجات في `results\bonus\`):

```powershell
.venv\Scripts\python.exe bonus\experiments\bench_free_path.py        # زمن B2: ‏16x16، ‏10 كلمات ← b2_benchmark.{csv,json}
.venv\Scripts\python.exe bonus\experiments\eval_arabic_vs_english.py  # مسحات ارتباك/دقة/تمويه/نقاط مفقودة B1 ← b1_*
.venv\Scripts\python.exe bonus\experiments\diagnose_p09.py           # ضغط وهج/تمويه شاشة الهاتف + قياس أداء
```

النتائج المقاسة للـ bonus (التفاصيل في `results\bonus\` و
`docs\bonus\FINAL_DELIVERY_REPORT.md`): بحث B2 الشامل النموذجي ≈0.73ms
وسيطًا على 16×16/‏10 كلمات (المحدود المضغوط ≈24.9ms)؛ دقة B1 الاصطناعية
Top-1 ≈99.3% خطوط مرئية / 92.3% خطوط غير مرئية، أصغر خلية موثوقة ≈42px،
وضغط النقاط المفقودة يهبط بـ Top-1 إلى ≈11.9% (‏Top-3 ≈74.6%).

حدود الـ bonus: حروف عربية منعزلة مطبوعة فقط (لا خط متصل) — التمويه
الشديد (σ ≥ 2.2) قد يختلق نقاطًا خافتة، ونقاط `ش` الثلاث المندمجة تحت
المنظور+الوهج قد تحتاج بحثًا متسامحًا أو تصويتًا زمنيًا لتُقرأ بدقة.
اختبارات العربية ترسم الحروف بخطوط النظام (مجلد Fonts في Windows؛ على
Linux خط Noto Naskh إن وُجد، مثال حزمة `fonts-noto-core`). التوثيق الكامل
للـ bonus: ‏`bonus\README.md` و`docs\bonus\`.

## 4. اختبارات الوحدة

الاختبارات سكربتات مستقلة (لا حاجة إلى pytest):

```powershell
.venv\Scripts\python.exe tests\test_reader.py
.venv\Scripts\python.exe tests\test_search.py
.venv\Scripts\python.exe tests\test_grid.py
```

- ‏`test_reader.py`: استخراج خلايا القارئ، خلية فارغة، حروف سهلة،
  أفضل 3 مرشّحين مرتّبين.
- ‏`test_search.py`: الاتجاهات الثمانية، كلمات متقاطعة/متكرّرة، بحث متسامح
  مع شك، رفض البدائل في الخلايا الواثقة.
- ‏`test_grid.py`: أحجام/دورانات/ميلات الشبكة، الرفض، الجيران/المراكز،
  ترتيب الزوايا، ثبات المقياس، رفض الشبكات الصغيرة جدًا، ثبات الصور
  الحقيقية، مسح عشوائي.
- ‏`test_tracker.py` /‏ `test_occlusion.py`: تتبّع الدعم المرئي وإطلاقه،
  إخفاء الإغفال الزمني.
- ‏`tests\bonus\test_free_path.py`: بحث Trie/تراجع، عدم إعادة استعمال خلية،
  إبلاغ الاقتطاع المحدود، تنقّل طبقة المسارات (11 اختبارًا).
- ‏`tests\bonus\test_arabic.py`: تقسيم/تصنيف الحروف الـ28، محمّل كلمات
  UTF-8/BOM، بحث بالاتجاهات الثمانية بما فيها RTL ‏(9 اختبارات).
- ‏`tests\bonus\test_p09_regressions.py`: إنشاء حزمة التشخيص، استعادة النقاط
  الخافتة تحت وهج/تمويه شاشة الهاتف، وقایع مستقيمة مستقلة + إغفال، إعادة
  فحص TRACK المتفرقة/كشف الاستبدال، ترتيب `--mirror` ‏(5 اختبارات).
- ‏`tests\t6\run_t6_tests.py`: 8 فحوصات تقارن وحدات T6 بـ NumPy فقط بـ
  OpenCV ‏(DLT/RANSAC، التسوية، المورفولوجيا، المكونات المتصلة، NCC) وقارئ
  T6 بالقارئ الرئيسي؛ تكتب `results\t6\` (خروج 0 = لا فشل).

تشخيصات المتتبّع سكربتات مستقلة ليست تأكيدات: ‏`tracker_compare.py`
(مقارنة السياسات)، ‏`tracker_conditions.py` (الإغفال/الإضاءة)،
و`tracker_regression.py` (قبل/بعد مقابل خطوط `tests\fixtures\` الأساسية؛
أوضاع اختيارية `--benchmark`، ‏`--paired`، ‏`--conditions`، ‏`--previous`
بما فيها قياس 720p).

تشخيصات المتتبّع (تكتب نتائج قياسية في `results\T4\`):

```powershell
.venv\Scripts\python.exe tests\tracker_compare.py      # formerly t44_tracker_compare.py
.venv\Scripts\python.exe tests\tracker_conditions.py    # formerly t45_conditions.py
.venv\Scripts\python.exe tests\tracker_regression.py    # formerly t45_regression.py (--benchmark/--paired/--conditions optional)
```

اختبارات الـ Bonus وT6:

```powershell
.venv\Scripts\python.exe tests\bonus\test_free_path.py
.venv\Scripts\python.exe tests\bonus\test_p09_regressions.py
.venv\Scripts\python.exe tests\bonus\test_arabic.py
.venv\Scripts\python.exe tests\t6\run_t6_tests.py
```

أو شغّل الاختبارات الأساسية الخمسة في حلقة PowerShell واحدة:

```powershell
foreach ($t in "tests\test_reader.py", "tests\test_search.py", "tests\test_grid.py", "tests\test_tracker.py", "tests\test_occlusion.py") {
    .venv\Scripts\python.exe $t
}
```

## 5. أين تعيش النتائج

| المجلد / الملف | المحتويات |
| --- | --- |
| `results\T1\` | ملفات CSV المنظمة لمرشّحات T1 والصور المرشّحة |
| `results\T2\` | ‏CSV الكشف، والطبقات، والتسويات، وCSV/طبقات الرفض، وصورة الإسقاط |
| `results\T3\` | مصفوفة الارتباك، تحليل الأخطاء، مقارنة الثقوب، المرشّحات، الاتجاه، ‏CSV ‏البحث المتسامح، عرض القارئ |
| `results\T4\` | ‏CSV حدود T4، وJSON القياس، ‏`tracker_compare.*`، ‏`tracker_conditions.*`، ‏`t45_fix\t44_before_after.*` |
| `results\T5\` | ‏JSON إعادة الإسقاط T5 |
| `results\bonus\` | ‏CSV/JSON/PNG تقييمات B1/B2 |
| `results\t6\` | ‏JSON/CSV/تقرير اختبارات T6 و`t6_live.json` (آخر قراءة حية لـ T6) |
| `results\archive\` | التشغيلات المستبدَلة بطوابع زمنية (محفوظة كدليل، غير قياسية) |
| `data\photos\` | صور الإدخال المُنتقاة؛ ‏`snapshots\` مخرجات مفتاح `s` التشغيلية فقط (مستثناة من git) |

ملاحظة: مصادر المتتبّع/خط المعالجة المجمدة قبل التغيير، المستعملة في
`tests\tracker_regression.py`، تعيش في `tests\fixtures\` وليس في
`results\`. التقارير تعيش في `docs\`.

## 6. استكشاف الأخطاء وإصلاحها

- ‏**`No module named ar_wordsearch`** (أو `bonus` /‏ `t6_scratch`): شغّل من
  جذر المشروع — ‏`python -m ...` يحلّ الحزم من المجلد الحالي، والمسارات
  النسبية مثل `data\words\...` جذرية الأساس. عد إلى الجذر أولًا؛ لا تشغّل
  من داخل `ar_wordsearch\`.
- ‏**`No module named cv2`**: البيئة الافتراضية غير مفعّلة أو التبعيات غير
  مثبتة — فعّلها وشغّل `python -m pip install -r requirements.txt`.
- ‏**Linux ‏`ImportError: libGL.so.1`** عند استيراد OpenCV: ثبّت مكتبات
  الواجهة الرسومية بـ `sudo apt install -y libgl1 libglib2.0-0`.
- **الكاميرا لا تُفتح**: جرّب رقم مصدر آخر (مثل `1`)، أو استعمل فيديو
  محفوظًا / مجلد `data\photos` كمصدر.
- **الشبكة/الورقة لا تُكتشف**: تحقق من التأطير والإضاءة، ثم افحص الكاشف بـ
  `experiments\t2_demo.py data\photos`؛ أضف `--mirror` إن كانت كاميرتك تعكس الصورة.
- **وضع العربية في الـ bonus يفشل بـ `ModuleNotFoundError: PIL`**: ثبّت
  Pillow ‏(`python -m pip install pillow`)؛ هي مطلوبة فقط لتصوير الـ bonus.
- **تطبيق T6 المباشر بطيء**: هذا متوقّع — قارئ NumPy فقط يأخذ ~1.5–3 ثوانٍ
  لقراءة شبكة ولا يعيد القراءة إلا عند تحرّك الورقة.
