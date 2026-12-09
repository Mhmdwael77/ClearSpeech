/* ClearSpeech frontend (vanilla JS). Talks to src/api.py. All server data is inserted with textContent. */
"use strict";

// ------------------------------------------------------------------ i18n
const I18N = {
  en: {
    tagline: "Speech enhancement for noise-robust recognition in English and Arabic",
    nav_try: "Try it", nav_results: "Results", nav_how: "How it works",
    try_eyebrow: "Live demo", try_title: "Speech recognition that holds up in noise",
    try_lead: "Upload or record a clip. ClearSpeech cleans it with our pipeline and two baseline enhancers, transcribes every version, and lines them up as tracks you can play and compare.",
    audio: "Recording", drop_title: "Drop an audio file here or click to browse", drop_hint: "WAV, FLAC, MP3, OGG, WebM · up to 5 minutes",
    record: "Record", stop: "Stop", no_file: "No file selected", recorded: "Microphone recording",
    spoken_language: "Spoken language", enhancement: "Versions to compare",
    sg_desc: "Classical noise suppression",
    df_desc: "Pretrained neural enhancer",
    reference: "Reference transcript", reference_hint: "Optional. Without it, no accuracy numbers are shown.",
    run: "Transcribe & compare", running: "Transcribing", first_load: "the first request also loads the models",
    need_file: "Please choose or record an audio file first.", done: "Done in", seconds: "s",
    empty_try: "Run a clip to fill these tracks: our pipeline first, then each baseline.",
    ref_yes: "WER and CER are computed against your reference after language-specific normalization. Highlights show word errors in each transcript.",
    ref_no: "No reference transcript was given, so accuracy metrics are not shown. Compare the transcripts by listening.",
    warn_lang: "Whisper detects {d} speech ({p}%), but the selected language is {s}. Forcing the wrong language makes Whisper transliterate or translate, so the scores are meaningless. Switch the language and run again.",
    warn_ref_ar: "Your reference transcript is in Arabic script, but the selected language is English.",
    warn_ref_latin: "Your reference transcript is not in Arabic script, but the selected language is Arabic.",
    warning: "Check the language",
    warn_window: "The recording is {s} s long; ClearSpeech ASR (ours) transcribes only the first {w} s. Cut longer recordings into shorter clips.",
    lang_en: "English", lang_ar: "Arabic",
    lg_del: "missing word", lg_ins: "extra word", lg_sub: "substituted",
    cs_desc: "Our v4 mask network",
    cs_missing: "Not trained yet: run scripts/train_enhancer.py.",
    b_cs: "Our mask network, v4: 50 h of training speech, ASR-aware fine-tuning, chosen on English dev (16 kHz, no resampling)", f_params: "Parameters", f_hours: "Training audio (h)",
    m_clearspeech_net: "ClearSpeechNet (ours)",
    m_clearspeech_net_asr: "ClearSpeechNet-ASR (ours, v2)",
    m_clearspeech_net_v3: "ClearSpeechNet v3 (ours, 50 h)",
    m_clearspeech_net_v4: "ClearSpeechNet (ours)",
    cs_v3_desc: "Our model trained on ~50 h (LibriSpeech + MASC) with WHAM! + MUSAN noise.",
    cs_v4_desc: "v3 fine-tuned so the frozen Whisper encoder hears enhanced speech like clean speech.",
    b_cs_v3: "v3: same network, ~50 h of training speech, WHAM! + MUSAN noise",
    b_cs_v4: "v4: v3 + ASR-aware fine-tuning (frozen Whisper-encoder loss)",
    cs_asr_desc: "Our model v2: fine-tuned so the frozen Whisper encoder hears enhanced speech like clean speech.",
    b_cs_asr: "v2: fine-tuned with a frozen Whisper-encoder (ASR-aware) loss",
    v_original: "Original audio", m_none: "No enhancement", m_spectral_gating: "Spectral gating", m_deepfilternet2: "DeepFilterNet2", m_resample_control: "Resample-only control",
    enh_time: "Enhancement", asr_time: "ASR", alignment: "Errors vs. reference (normalized)",
    res_eyebrow: "Experiment results", res_title: "Does enhancement help Whisper?",
    res_lead: "Corpus-level WER on simulated noisy speech, computed from aggregated edit counts. English and Arabic are always reported separately; their word counts are never pooled.",
    run_label: "Run", language: "Language", part: "Split", test: "Held-out test", dev: "Development",
    k_clean: "Clean WER · no enhancement", k_zero: "0 dB WER · no enhancement", k_best: "Best method at 0 dB", k_target: "≥10% target (10 & 0 dB)",
    vs_clean: "pts above clean", rel_change_note: "relative WER change vs. un-enhanced", none_help: "no method improves",
    met: "Met", not_met: "Not met", methods_met: "methods meet it", dev_check: "dev check, target is defined on test", on_test: "on held-out test",
    chart_title: "WER vs. noise level", chart_sub: "95% bootstrap CI over utterances. Lower is better.",
    show_table: "Show as table", show_chart: "Show as chart",
    cmp_title: "Change vs. un-enhanced audio", cmp_sub: "Relative WER change (positive = enhancement helps, negative = it hurts) with paired-bootstrap 95% CI.",
    condition: "Condition", method: "Method", rel_change: "Rel. change", ci: "95% CI", p_worse: "P(not better)",
    target_title: "Proposal target", target_sub: "≥10% relative WER reduction, mean of 10 dB and 0 dB.", average: "Average", status: "Status",
    noise_title: "By noise category", noise_sub: "WER per noise type (noisy conditions only).", category: "Noise",
    ex_title: "Sentence examples", ex_sub: "Reference vs. what each pipeline transcribed.", more: "Show more", utterances: "utterances", minutes: "min of audio",
    speaker: "speaker", no_speaker: "no speaker id", c_clean: "Clean", wer: "WER", cer: "CER", no_runs: "No experiment runs found. Run python -m src.experiment and python -m src.report first.",
    how_eyebrow: "Method", how_title: "How ClearSpeech works", how_lead: "The result tables come from one controlled pipeline, run identically for English and Arabic with Whisper Small. In the app, our Arabic pipeline adds ClearSpeech ASR (step 5). Every value below is read from the live configuration.",
    s1_t: "Speech data", s1_p: "Read speech with reference transcripts, split into development and held-out test sets.",
    s2_t: "Noise", s2_p: "MUSAN noise recordings. Each noise file is used in exactly one of dev or test, so test noise is unseen.",
    s3_t: "Controlled mixing", s3_p: "Each utterance gets one noise segment (seeded file + offset) reused at every SNR, so conditions differ only in noise level. Achieved SNR is verified; mixtures are rescaled, never clipped.",
    s4_t: "Enhancement", s4_p: "The same noisy file goes through independent front-ends: none, spectral gating, DeepFilterNet2, the resample-only control and ClearSpeechNet. The resample-only control isolates the effect of the 16→48→16 kHz conversion that DeepFilterNet2 needs.",
    s5_t: "Recognizer", s5_p: "Result tables: one frozen Whisper Small checkpoint for every condition and both languages, never fine-tuned, fixed decoding. App: the baselines always use Whisper Small; ours uses Whisper Small in English and ClearSpeech ASR in Arabic. ClearSpeech ASR is our Egyptian Arabic recognizer: Whisper Large-v3 Turbo fine-tuned with LoRA (rank 16) on our own Egyptian Arabic recordings + MGB-3. It scores 30.53% WER on the MGB-3 test set, vs 45.95% for the base model without our adapter. In Arabic, ours therefore changes both the enhancer and the recognizer. The Arabic result tables were measured with Whisper Small and not re-run.",
    s6_t: "Text normalization", s6_p: "Applied identically to references and predictions, per language. Arabic spelling forms are not merged unless explicitly enabled.",
    s7_t: "Metrics & uncertainty", s7_p: "Corpus WER/CER from summed substitutions, deletions and insertions; relative WER reduction vs. the un-enhanced input; paired bootstrap confidence intervals; processing time and real-time factor.",
    b_none: "Noisy audio straight to Whisper", b_sg: "noisereduce, profile estimated from the noisy signal", b_df: "Pretrained neural filter at 48 kHz", b_rs: "16→48→16 kHz, no enhancement",
    rules_title: "Research integrity rules", rules_sub: "Built into the code, not just the write-up.",
    r1: "Whisper Small is never fine-tuned; weights are frozen. ClearSpeech ASR was fine-tuned before this study and is not retrained here.", r2: "Spectral-gating settings are tuned on development data only; test runs refuse untuned settings.",
    r3: "Development and test use disjoint noise files and disjoint utterances.", r4: "English and Arabic are scored separately.",
    r5: "Negative results (enhancement making WER worse) are kept and shown.", r6: "Accuracy is only shown when a reference transcript exists.", r7: "ClearSpeech ASR's adapter is used inside the project only and is never published.",
    f_ar_app: "Ours, Arabic", f_window: "Window", f_mgb3: "MGB-3 test WER",
    f_dataset: "Dataset", f_splits: "Splits", f_per_part: "Utterances / split", f_seed: "Seed", f_audit: "Separation audit", passed: "passed", failed: "failed",
    f_source: "Source", f_categories: "Categories", f_files: "Files / category / split", f_snrs: "SNRs", f_peak: "Peak limit",
    f_task: "Task", f_temp: "Temperature", f_beam: "Beam size", f_lang: "Language", f_device: "Device", f_tuned: "Tuned on dev",
    f_boot: "Bootstrap resamples", on: "on", off: "off", cpu: "CPU",
    footer: "ClearSpeech · DSAI 456 Speech Recognition, Zewail City. Result tables: Whisper Small, both languages, 200 test utterances each; see confidence intervals.",
    badge: "DSAI 456 course project, Zewail City", cta_try: "Try it with your audio", cta_results: "See the results",
    stat_hours: "training speech", stat_params: "parameters", sg_cs: "(noise removal, ours)", sg_echo: "(speech-to-text, ours)",
    stat_mgb3: "WER on MGB-3 test, vs 46.0% for the base model", stat_echo_params: "parameters, 13.9 M of them fine-tuned (LoRA)",
    fact_en: "English: ClearSpeechNet + Whisper Small", fact_ar: "Arabic: ClearSpeechNet + ClearSpeech ASR",
    hero_noisy: "Noisy input", hero_clean: "Enhanced by ClearSpeechNet", d_vs: "pts vs. original",
    rep_detected: "Repetition detected (hallucination)", rep_retry: "Retry: decoded again with temperature fallback. The transcript below is the retry.",
    rep_still: "The retry still repeats. Treat this transcript as unreliable.", rep_none: "No retry was possible.",
    rep_first: "First pass (looped)", rep_badge: "Retry",
    reference_ph: "Type what was said to get WER and CER",
    sec_ours: "Our pipeline", sec_base: "Baselines", base_note: "Each transcribed by a frozen Whisper Small",
    ours_note_en: "ClearSpeechNet, then Whisper Small", ours_note_ar: "ClearSpeechNet, then ClearSpeech ASR",
    d_better: "fewer word errors than the original audio", d_worse: "more word errors than the original audio",
    d_same: "Same word error rate as the original audio", d_unit: "pts WER", play: "Play", pause: "Pause",
    err_network: "Could not reach the ClearSpeech server. Is python -m src.api running?",
  },
  ar: {
    tagline: "تحسين الكلام لتعرّف أدق وسط الضوضاء، بالإنجليزية والعربية",
    nav_try: "جرّب", nav_results: "النتائج", nav_how: "كيف يعمل",
    try_eyebrow: "تجربة مباشرة", try_title: "تعرّف على الكلام يصمد أمام الضوضاء",
    try_lead: "ارفع مقطعًا أو سجّله. ينظّفه ClearSpeech بمسارنا وبطريقتين للمقارنة، ثم يفرّغ كل نسخة ويعرضها كمسارات تسمعها وتقارن بينها.",
    audio: "التسجيل", drop_title: "اسحب ملفًا صوتيًا هنا أو اضغط للاختيار", drop_hint: "WAV و FLAC و MP3 و OGG و WebM · حتى ٥ دقائق",
    record: "تسجيل", stop: "إيقاف", no_file: "لم يتم اختيار ملف", recorded: "تسجيل من الميكروفون",
    spoken_language: "لغة الكلام", enhancement: "النسخ المطلوب مقارنتها",
    sg_desc: "كبت ضوضاء تقليدي",
    df_desc: "محسِّن عصبي مدرَّب مسبقًا",
    reference: "النص المرجعي", reference_hint: "اختياري. بدونه لا تُعرض أرقام دقة.",
    run: "فرّغ وقارن", running: "جارٍ التفريغ", first_load: "أول طلب يحمّل النماذج أيضًا",
    need_file: "من فضلك اختر ملفًا صوتيًا أو سجّل مقطعًا أولًا.", done: "تم خلال", seconds: "ث",
    empty_try: "شغّل مقطعًا لتمتلئ هذه المسارات: مسارنا أولًا ثم كل طريقة مقارنة.",
    ref_yes: "تم حساب WER و CER مقارنةً بالنص المرجعي بعد التطبيع الخاص باللغة. الألوان توضّح أخطاء الكلمات في كل تفريغ.",
    ref_no: "لم يُدخل نص مرجعي، لذلك لا تُعرض مقاييس الدقة. قارن بين التفريغات بالاستماع.",
    warn_lang: "Whisper يكتشف أن الكلام {d} ({p}٪)، لكن اللغة المختارة {s}. فرض لغة خاطئة يجعل Whisper يكتب الكلام بحروف لغة أخرى أو يترجمه، فتصبح الأرقام بلا معنى. غيّر اللغة وأعد التشغيل.",
    warn_ref_ar: "النص المرجعي مكتوب بالحروف العربية، لكن اللغة المختارة هي الإنجليزية.",
    warn_ref_latin: "النص المرجعي غير مكتوب بالحروف العربية، لكن اللغة المختارة هي العربية.",
    warning: "تحقق من اللغة",
    warn_window: "مدة التسجيل {s} ثانية، وClearSpeech ASR (نموذجنا) يكتب أول {w} ثانية فقط. قسّم التسجيلات الطويلة إلى مقاطع أقصر.",
    lang_en: "الإنجليزية", lang_ar: "العربية",
    lg_del: "كلمة ناقصة", lg_ins: "كلمة زائدة", lg_sub: "استبدال",
    cs_desc: "شبكة القناع الخاصة بنا، الإصدار ٤",
    cs_missing: "لم يُدرَّب بعد: شغّل scripts/train_enhancer.py.",
    b_cs: "شبكة القناع، الإصدار ٤: ٥٠ ساعة كلام تدريب وضبط واعٍ بالتعرّف، اختيرت على بيانات التطوير الإنجليزية (١٦ كيلوهرتز، بدون إعادة تشكيل)", f_params: "عدد المعاملات", f_hours: "ساعات صوت التدريب",
    m_clearspeech_net: "ClearSpeechNet (نموذجنا)",
    m_clearspeech_net_asr: "ClearSpeechNet-ASR (نموذجنا، الإصدار ٢)",
    m_clearspeech_net_v3: "ClearSpeechNet v3 (نموذجنا، ٥٠ ساعة)",
    m_clearspeech_net_v4: "ClearSpeechNet (نموذجنا)",
    cs_v3_desc: "نموذجنا مدرَّب على حوالي ٥٠ ساعة (LibriSpeech و MASC) مع ضوضاء WHAM! و MUSAN.",
    cs_v4_desc: "الإصدار ٣ مع إعادة تدريب بحيث يسمع مشفّر Whisper المجمّد الكلام المحسَّن كأنه نظيف.",
    b_cs_v3: "الإصدار ٣: نفس الشبكة، حوالي ٥٠ ساعة كلام تدريب، وضوضاء WHAM! و MUSAN",
    b_cs_v4: "الإصدار ٤: الإصدار ٣ مع تدريب واعٍ بالتعرّف (خسارة مشفّر Whisper المجمّد)",
    cs_asr_desc: "الإصدار ٢ من نموذجنا: مُعاد تدريبه بحيث يسمع مشفّر Whisper المجمّد الكلام المحسَّن كأنه نظيف.",
    b_cs_asr: "الإصدار ٢: مُدرَّب بخسارة مبنية على مشفّر Whisper المجمّد (واعٍ بالتعرّف)",
    v_original: "الصوت الأصلي", m_none: "بدون تحسين", m_spectral_gating: "البوابة الطيفية", m_deepfilternet2: "DeepFilterNet2", m_resample_control: "إعادة التشكيل فقط (ضابط)",
    enh_time: "التحسين", asr_time: "التعرّف", alignment: "الأخطاء مقارنةً بالمرجع (بعد التطبيع)",
    res_eyebrow: "نتائج التجارب", res_title: "هل يساعد تحسين الكلام Whisper؟",
    res_lead: "معدل خطأ الكلمات على مستوى المجموعة لكلام مضاف إليه ضوضاء، محسوب من مجموع أخطاء التحرير. الإنجليزية والعربية تُعرضان منفصلتين دائمًا ولا تُدمج أعداد كلماتهما.",
    run_label: "التجربة", language: "اللغة", part: "المجموعة", test: "الاختبار المحجوز", dev: "التطوير",
    k_clean: "WER للصوت النظيف · بدون تحسين", k_zero: "WER عند ٠ ديسيبل · بدون تحسين", k_best: "أفضل طريقة عند ٠ ديسيبل", k_target: "هدف ≥١٠٪ (١٠ و٠ ديسيبل)",
    vs_clean: "نقطة فوق النظيف", rel_change_note: "التغيّر النسبي في WER مقارنةً بدون تحسين", none_help: "لا توجد طريقة تُحسّن",
    met: "تحقق", not_met: "لم يتحقق", methods_met: "طرق تحققه", dev_check: "فحص على التطوير، الهدف معرّف على الاختبار", on_test: "على مجموعة الاختبار",
    chart_title: "WER مقابل مستوى الضوضاء", chart_sub: "فترة ثقة ٩٥٪ بالـ bootstrap على الجمل. الأقل أفضل.",
    show_table: "عرض كجدول", show_chart: "عرض كرسم",
    cmp_title: "التغيّر مقارنةً بالصوت بدون تحسين", cmp_sub: "التغيّر النسبي في WER (موجب = التحسين يساعد، سالب = يضر) مع فترة ثقة ٩٥٪ بالـ bootstrap المزدوج.",
    condition: "الحالة", method: "الطريقة", rel_change: "التغيّر النسبي", ci: "فترة الثقة ٩٥٪", p_worse: "احتمال عدم التحسن",
    target_title: "هدف المقترح", target_sub: "انخفاض نسبي ≥١٠٪ في WER، متوسط ١٠ و٠ ديسيبل.", average: "المتوسط", status: "الحالة",
    noise_title: "حسب نوع الضوضاء", noise_sub: "WER لكل نوع ضوضاء (الحالات المشوّشة فقط).", category: "الضوضاء",
    ex_title: "أمثلة من الجمل", ex_sub: "النص المرجعي مقابل ما فرّغه كل مسار.", more: "عرض المزيد", utterances: "جملة", minutes: "دقيقة صوت",
    speaker: "المتحدث", no_speaker: "لا يوجد معرّف متحدث", c_clean: "نظيف", wer: "WER", cer: "CER", no_runs: "لا توجد تجارب. شغّل python -m src.experiment ثم python -m src.report أولًا.",
    how_eyebrow: "المنهجية", how_title: "كيف يعمل ClearSpeech", how_lead: "جداول النتائج تأتي من مسار واحد مضبوط يُشغَّل بنفس الطريقة للإنجليزية والعربية مع Whisper Small. في التطبيق، يضيف مسارنا العربي ClearSpeech ASR (الخطوة ٥). كل قيمة أدناه مقروءة من الإعدادات الحالية.",
    s1_t: "بيانات الكلام", s1_p: "كلام مقروء مع نصوصه المرجعية، مقسّم إلى مجموعة تطوير ومجموعة اختبار محجوزة.",
    s2_t: "الضوضاء", s2_p: "تسجيلات ضوضاء من MUSAN. كل ملف ضوضاء يُستخدم في التطوير أو الاختبار فقط، فتكون ضوضاء الاختبار غير مرئية مسبقًا.",
    s3_t: "خلط مضبوط", s3_p: "كل جملة تأخذ مقطع ضوضاء واحدًا (ملف وموضع محددان بالبذرة) يُعاد استخدامه في كل مستويات SNR، فيختلف الشرط في مستوى الضوضاء فقط. يتم التحقق من SNR الفعلي، والخلطات تُصغَّر ولا تُقصّ.",
    s4_t: "التحسين", s4_p: "نفس الملف المشوّش يمر بمعالجات مستقلة: بدون تحسين، البوابة الطيفية، DeepFilterNet2، مسار إعادة التشكيل فقط، و ClearSpeechNet. مسار إعادة التشكيل فقط يعزل أثر التحويل ١٦←٤٨←١٦ كيلوهرتز الذي يحتاجه DeepFilterNet2.",
    s5_t: "نموذج التعرّف", s5_p: "جداول النتائج: نسخة واحدة مجمّدة من Whisper Small لكل الحالات وكلتا اللغتين، بدون ضبط دقيق، وإعدادات فك ترميز ثابتة. التطبيق: المقارنات تستخدم Whisper Small دائمًا، ونموذجنا يستخدم Whisper Small في الإنجليزية و ClearSpeech ASR في العربية. ClearSpeech ASR هو نموذجنا للتعرّف على العربية المصرية: Whisper Large-v3 Turbo مضبوط ضبطًا دقيقًا بـ LoRA (رتبة ١٦) على تسجيلاتنا بالعربية المصرية و MGB-3. يحقق ‎30.53%‎ WER على اختبار MGB-3، مقابل ‎45.95%‎ للنموذج الأساسي بدون الـ adapter بتاعنا. لذلك في العربية يغيّر نموذجنا المحسِّن ونموذج التعرّف معًا. الجداول العربية مقاسة بـ Whisper Small ولم يُعَد تشغيلها.",
    s6_t: "تطبيع النص", s6_p: "يُطبّق بنفس الطريقة على المرجع والتفريغ، لكل لغة على حدة. أشكال الإملاء العربية لا تُدمج إلا إذا فُعِّل ذلك صراحةً.",
    s7_t: "المقاييس وعدم اليقين", s7_p: "WER/CER على مستوى المجموعة من مجموع الاستبدالات والحذف والإضافات، والانخفاض النسبي مقارنةً بالمدخل بدون تحسين، وفترات ثقة bootstrap مزدوجة، وزمن المعالجة ومعامل الزمن الحقيقي.",
    b_none: "الصوت المشوّش مباشرةً إلى Whisper", b_sg: "noisereduce، مع تقدير الضوضاء من الإشارة نفسها", b_df: "مرشّح عصبي مدرّب على ٤٨ كيلوهرتز", b_rs: "١٦←٤٨←١٦ كيلوهرتز بدون تحسين",
    rules_title: "قواعد النزاهة البحثية", rules_sub: "مطبّقة داخل الكود، وليس في التقرير فقط.",
    r1: "لا يتم ضبط Whisper Small أبدًا؛ الأوزان مجمّدة. ClearSpeech ASR ضُبط قبل هذه الدراسة ولا يُعاد تدريبه هنا.", r2: "إعدادات البوابة الطيفية تُضبط على بيانات التطوير فقط، وتشغيل الاختبار يرفض الإعدادات غير المضبوطة.",
    r3: "التطوير والاختبار يستخدمان ملفات ضوضاء وجملًا منفصلة تمامًا.", r4: "الإنجليزية والعربية تُقيَّمان منفصلتين.",
    r5: "النتائج السلبية (عندما يسوء WER بعد التحسين) تُحفظ وتُعرض.", r6: "الدقة تُعرض فقط عند وجود نص مرجعي.", r7: "ملف تكييف ClearSpeech ASR يُستخدم داخل المشروع فقط ولا يُنشر أبدًا.",
    f_ar_app: "نموذجنا، العربية", f_window: "النافذة", f_mgb3: "WER على اختبار MGB-3",
    f_dataset: "البيانات", f_splits: "المجموعات", f_per_part: "جمل / مجموعة", f_seed: "البذرة", f_audit: "فحص الفصل", passed: "ناجح", failed: "فاشل",
    f_source: "المصدر", f_categories: "الأنواع", f_files: "ملفات / نوع / مجموعة", f_snrs: "قيم SNR", f_peak: "حد القمة",
    f_task: "المهمة", f_temp: "درجة الحرارة", f_beam: "حجم الشعاع", f_lang: "اللغة", f_device: "الجهاز", f_tuned: "مضبوط على التطوير",
    f_boot: "عينات bootstrap", on: "مفعّل", off: "معطّل", cpu: "المعالج",
    footer: "ClearSpeech · مقرر DSAI 456 التعرّف على الكلام، جامعة زويل. جداول النتائج: Whisper Small لكلتا اللغتين، ٢٠٠ جملة اختبار لكل لغة؛ راجع فترات الثقة.",
    badge: "مشروع مقرر DSAI 456، جامعة زويل", cta_try: "جرّبه بصوتك", cta_results: "شاهد النتائج",
    stat_hours: "كلام تدريب", stat_params: "معامل", sg_cs: "(إزالة الضوضاء، نموذجنا)", sg_echo: "(تحويل الكلام لنص، نموذجنا)",
    stat_mgb3: "WER على اختبار MGB-3، مقابل ‎46.0%‎ للنموذج الأساسي", stat_echo_params: "معامل، منها ‎13.9 M‎ مضبوطة بـ LoRA",
    fact_en: "الإنجليزية: ClearSpeechNet + Whisper Small", fact_ar: "العربية: ClearSpeechNet + ClearSpeech ASR",
    hero_noisy: "الصوت المشوّش", hero_clean: "بعد ClearSpeechNet", d_vs: "نقطة مقارنةً بالأصلي",
    rep_detected: "تكرار في النص (هلوسة من نموذج التعرّف)", rep_retry: "إعادة: فُكّ الترميز مرة ثانية مع رفع درجة الحرارة تدريجيًا. النص المعروض هو نتيجة الإعادة.",
    rep_still: "الإعادة ما زالت تكرّر. لا تعتمد على هذا النص.", rep_none: "لم تكن الإعادة ممكنة.",
    rep_first: "المحاولة الأولى (المتكرّرة)", rep_badge: "إعادة",
    reference_ph: "اكتب الكلام المنطوق لحساب WER و CER",
    sec_ours: "مسارنا", sec_base: "المقارنات", base_note: "كلها يفرّغها Whisper Small مجمّد",
    ours_note_en: "ClearSpeechNet ثم Whisper Small", ours_note_ar: "ClearSpeechNet ثم ClearSpeech ASR",
    d_better: "أخطاء كلمات أقل من الصوت الأصلي", d_worse: "أخطاء كلمات أكثر من الصوت الأصلي",
    d_same: "نفس معدل الخطأ مثل الصوت الأصلي", d_unit: "نقطة WER", play: "تشغيل", pause: "إيقاف مؤقت",
    err_network: "تعذّر الاتصال بخادم ClearSpeech. هل يعمل python -m src.api؟",
  },
};

// Final setup: one ClearSpeechNet (v4, method key clearspeech_net_v4 in the result tables; "clearspeech_net" on the
// Try-it page). Archived v1-v3 rows stay in the stored result tables but are not shown here.
const METHODS = ["none", "spectral_gating", "deepfilternet2", "resample_control", "clearspeech_net_v4"];
const SERIES_VAR = { none: "--s1", spectral_gating: "--s2", deepfilternet2: "--s3", resample_control: "--s4", clearspeech_net: "--s5", clearspeech_net_v4: "--s5", original: "--s1" };
const MARKERS = { none: "circle", spectral_gating: "square", deepfilternet2: "triangle", resample_control: "diamond",
  clearspeech_net: "triangleDown", clearspeech_net_asr: "plus", clearspeech_net_v3: "square", clearspeech_net_v4: "diamond" };
const CONDITIONS = ["clean", "snr20", "snr10", "snr0"];

const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};
let uiLang = store.get("cs-ui-lang") === "ar" ? "ar" : "en";
const t = (k) => (I18N[uiLang][k] ?? I18N.en[k] ?? k);
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const $ = (sel) => document.querySelector(sel);
const fmtPct = (v, d = 1) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
const fmtSigned = (v, d = 1) => (v == null ? "–" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(d)}%`);
const condLabel = (c) => (c === "clean" ? t("c_clean") : `${c.replace("snr", "")} dB`);
const methodLabel = (m) => t(`m_${m}`);
const isOurs = (m) => String(m || "").startsWith("clearspeech_net");
// Results page: keep only the final setup's methods (the stored tables themselves are unchanged).
const onlyShown = (rep) => {
  const keep = (rows) => (rows || []).filter((r) => !r.method || METHODS.includes(r.method));
  return { ...rep, summary: keep(rep.summary), comparisons: keep(rep.comparisons), target: keep(rep.target), by_noise: keep(rep.by_noise) };
};

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "style") node.style.cssText = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}
const svgEl = (tag, attrs = {}) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};
const keyLine = (method) => el("i", { class: "key", style: `background:var(${SERIES_VAR[method]})` });

async function api(path, options) {
  let res;
  try { res = await fetch(path, options); } catch { throw new Error(t("err_network")); }
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) throw new Error((body && body.detail) || `HTTP ${res.status}`);
  return body;
}

// ------------------------------------------------------------------ shell: language, theme, routing
function applyI18n() {
  document.documentElement.lang = uiLang;
  document.documentElement.dir = uiLang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((n) => { n.textContent = t(n.dataset.i18n); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((n) => { n.placeholder = t(n.dataset.i18nPlaceholder); });
  $("#ui-lang").textContent = uiLang === "ar" ? "EN" : "ع";
  $("#rec-btn").querySelector("[data-i18n]").textContent = recorder ? t("stop") : t("record");
  if (!currentFile) $("#file-name").textContent = t("no_file");
  if (lastTry) renderTry(lastTry);
  if (report) renderReport();
  if (info) renderHow();
  $("#chart-table-toggle").textContent = $("#chart-table").hidden ? t("show_table") : t("show_chart");
}

$("#ui-lang").addEventListener("click", () => {
  uiLang = uiLang === "ar" ? "en" : "ar";
  store.set("cs-ui-lang", uiLang);
  applyI18n();
});

const savedTheme = store.get("cs-theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("#theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  store.set("cs-theme", document.documentElement.dataset.theme);
  if (report) renderChart();
  redrawPlayers();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (report) renderChart(); redrawPlayers(); });

const PAGES = ["try", "results", "how"];
function route() {
  const page = PAGES.includes(location.hash.slice(1)) ? location.hash.slice(1) : "try";
  for (const p of PAGES) {
    $(`#page-${p}`).hidden = p !== page;
    $(`#tab-${p}`).setAttribute("aria-selected", String(p === page));
  }
  if (page === "results" && !runsLoaded) loadRuns();
  if (page === "how" && !info) loadInfo();
  if (page === "results" && report) requestAnimationFrame(renderChart);
}
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => { location.hash = b.dataset.page; }));
window.addEventListener("hashchange", route);

function segmented(container, onChange) {
  container.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-value]");
    if (!b) return;
    container.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    onChange(b.dataset.value);
  });
}
const segValue = (container) => container.querySelector('[aria-pressed="true"]')?.dataset.value;

// ------------------------------------------------------------------ waveform players
// Each audio version is drawn as a waveform you can play and scrub: the visible difference between
// the noisy original and the cleaned versions is the point of the demo.
const players = new Set();
const peaksCache = new Map();
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const fmtTime = (s) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "–:––");

function loadPeaks(src) {
  if (!peaksCache.has(src)) {
    peaksCache.set(src, (async () => {
      const data = await (await fetch(src)).arrayBuffer();
      const ctx = new OfflineAudioContext(1, 1, 16000);
      const buf = await ctx.decodeAudioData(data);
      const ch = buf.getChannelData(0);
      const N = 1600, step = Math.max(1, Math.floor(ch.length / N)), out = new Float32Array(N);
      let max = 1e-6;
      for (let i = 0; i < N; i++) {
        let m = 0;
        for (let j = i * step, e = Math.min(ch.length, j + step); j < e; j++) { const a = Math.abs(ch[j]); if (a > m) m = a; }
        out[i] = m; if (m > max) max = m;
      }
      for (let i = 0; i < N; i++) out[i] /= max;
      return out;
    })());
  }
  return peaksCache.get(src);
}

function drawWave(p) {
  const { canvas, audio, peaks } = p;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const color = cssVar(p.colorVar) || cssVar("--s1");
  const bar = 2, gap = 1.5, n = Math.max(1, Math.floor(w / (bar + gap)));
  const prog = audio.duration ? audio.currentTime / audio.duration : 0;
  const ease = (x) => 1 - Math.pow(1 - x, 3);
  for (let i = 0; i < n; i++) {
    let v = 0;
    if (peaks) {
      const a = Math.floor((i / n) * peaks.length), b = Math.max(a + 1, Math.floor(((i + 1) / n) * peaks.length));
      for (let k = a; k < b; k++) if (peaks[k] > v) v = peaks[k];
      const delay = (i / n) * 0.5;
      v *= ease(Math.min(1, Math.max(0, (p.reveal - delay) / 0.5)));
    }
    const bh = Math.max(2, v * (h - 2));
    ctx.globalAlpha = i / n < prog ? 1 : peaks ? 0.38 : 0.25;
    ctx.fillStyle = color;
    ctx.fillRect(i * (bar + gap), (h - bh) / 2, bar, bh);
  }
  ctx.globalAlpha = 1;
}
const redrawPlayers = () => players.forEach((p) => (p.root.isConnected ? drawWave(p) : players.delete(p)));
const waveObserver = new ResizeObserver(redrawPlayers);

const playIcons = () => {
  const a = svgEl("svg", { class: "i-play", viewBox: "0 0 24 24", fill: "currentColor", "aria-hidden": "true" });
  a.append(svgEl("path", { d: "M7 4.5v15a1 1 0 0 0 1.5.86l12.5-7.5a1 1 0 0 0 0-1.72L8.5 3.64A1 1 0 0 0 7 4.5z" }));
  const b = svgEl("svg", { class: "i-pause", viewBox: "0 0 24 24", fill: "currentColor", "aria-hidden": "true" });
  b.append(svgEl("rect", { x: 6, y: 4, width: 4, height: 16, rx: 1 }), svgEl("rect", { x: 14, y: 4, width: 4, height: 16, rx: 1 }));
  return [a, b];
};

function wavePlayer(src, colorVar, label) {
  const audio = el("audio", { preload: "metadata", src });
  const btn = el("button", { class: "play", type: "button", style: `--pc:var(${colorVar})`, "aria-label": `${t("play")}: ${label}` }, ...playIcons());
  const canvas = el("canvas", { "aria-hidden": "true" });
  const box = el("div", { class: "wave-box" }, canvas);
  const time = el("span", { class: "wave-time", text: "–:––" });
  const root = el("div", { class: "player" }, btn, box, time, audio);
  const p = { root, canvas, audio, colorVar, peaks: null, reveal: 1 };
  players.add(p);
  const tick = () => { drawWave(p); time.textContent = fmtTime(audio.currentTime); if (!audio.paused) requestAnimationFrame(tick); };
  btn.addEventListener("click", () => {
    if (audio.paused) { players.forEach((o) => o !== p && o.audio.pause()); audio.play(); } else audio.pause();
  });
  audio.addEventListener("play", () => { root.classList.add("playing"); btn.setAttribute("aria-label", `${t("pause")}: ${label}`); tick(); });
  const stop = () => { root.classList.remove("playing"); btn.setAttribute("aria-label", `${t("play")}: ${label}`); drawWave(p); };
  audio.addEventListener("pause", stop);
  audio.addEventListener("ended", () => { audio.currentTime = 0; stop(); time.textContent = fmtTime(audio.duration); });
  audio.addEventListener("loadedmetadata", () => { time.textContent = fmtTime(audio.duration); });
  box.addEventListener("click", (e) => {
    if (!audio.duration) return;
    const r = box.getBoundingClientRect();
    audio.currentTime = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * audio.duration;
    drawWave(p);
  });
  loadPeaks(src).then((pk) => {
    p.peaks = pk;
    if (reduceMotion) { drawWave(p); return; }
    p.reveal = 0;
    const t0 = performance.now();
    const grow = (now) => { p.reveal = Math.min(1, (now - t0) / 700); drawWave(p); if (p.reveal < 1) requestAnimationFrame(grow); };
    requestAnimationFrame(grow);
  }).catch(() => drawWave(p));
  waveObserver.observe(box);
  requestAnimationFrame(() => drawWave(p));
  return root;
}

// ------------------------------------------------------------------ TRY IT
let currentFile = null;
let recorder = null;
let lastTry = null;
let tryLang = "en";
segmented($("#lang-seg"), (v) => { tryLang = v; $("#reference").dir = v === "ar" ? "rtl" : "auto"; });

function setFile(file, label) {
  currentFile = file;
  $("#file-name").textContent = label || file.name;
  const p = $("#preview");
  if (p.src) { peaksCache.delete(p.src); URL.revokeObjectURL(p.src); }
  p.src = URL.createObjectURL(file);
  $("#input-player").replaceChildren(wavePlayer(p.src, "--s1", label || file.name));
  $("#try-form").classList.add("has-file");
}
$("#file-input").addEventListener("change", (e) => { if (e.target.files[0]) setFile(e.target.files[0]); });
const dz = $("#dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) setFile(f); });

$("#rec-btn").addEventListener("click", async () => {
  const btn = $("#rec-btn");
  if (recorder) { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((tr) => tr.stop());
      const type = recorder.mimeType || "audio/webm";
      const ext = type.includes("ogg") ? "ogg" : type.includes("mp4") ? "m4a" : "webm";
      setFile(new File(chunks, `recording.${ext}`, { type }), t("recorded"));
      recorder = null;
      btn.classList.remove("recording");
      btn.querySelector("[data-i18n]").textContent = t("record");
    };
    recorder.start();
    btn.classList.add("recording");
    btn.querySelector("[data-i18n]").textContent = t("stop");
  } catch (err) {
    setStatus($("#try-status"), err.message, true);
  }
});

function setStatus(node, text, isError = false, busy = false) {
  node.replaceChildren();
  node.classList.toggle("error", isError);
  if (busy) node.append(el("span", { class: "spinner", "aria-hidden": "true" }));
  if (text) node.append(el("span", { text }));
}

$("#try-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const status = $("#try-status");
  if (!currentFile) { setStatus(status, t("need_file"), true); return; }
  const fd = new FormData();
  fd.append("file", currentFile, currentFile.name || "audio.wav");
  fd.append("language", tryLang);
  fd.append("spectral_gating", $("#use-sg").checked);
  fd.append("deepfilternet2", $("#use-df").checked);
  fd.append("clearspeech_net", $("#use-cs").checked);
  fd.append("reference", $("#reference").value);
  const btn = $("#run-btn");
  btn.disabled = true;
  const t0 = performance.now();
  const tick = () => setStatus(status, `${t("running")}… ${Math.round((performance.now() - t0) / 1000)} ${t("seconds")} · ${t("first_load")}`, false, true);
  tick();
  const timer = setInterval(tick, 1000);
  try {
    lastTry = await api("/api/transcribe", { method: "POST", body: fd });
    renderTry(lastTry);
    setStatus(status, `${t("done")} ${((performance.now() - t0) / 1000).toFixed(1)} ${t("seconds")}`);
  } catch (err) {
    setStatus(status, err.message, true);
  } finally {
    clearInterval(timer);
    btn.disabled = false;
  }
});

function renderAlignment(ops, dir) {
  const box = el("div", { class: "align", dir });
  ops.forEach((o, i) => {
    if (i) box.append(" ");
    if (o.op === "equal") box.append(o.hyp.join(" "));
    else if (o.op === "delete") box.append(el("del", { text: o.ref.join(" "), title: t("lg_del") }));
    else if (o.op === "insert") box.append(el("ins", { text: o.hyp.join(" "), title: t("lg_ins") }));
    else box.append(el("span", { class: "sub" }, el("del", { text: o.ref.join(" ") }), el("ins", { text: o.hyp.join(" ") })));
  });
  return box;
}

function renderTry(res) {
  $("#try-empty").hidden = true;
  $("#try-results").hidden = false;
  const warn = $("#lang-warn");
  const langName = (c) => (I18N[uiLang][`lang_${c}`] ? t(`lang_${c}`) : c);
  const msgs = (res.warnings || []).map((w) => w.code === "language_mismatch"
    ? t("warn_lang").replace("{d}", langName(w.detected)).replace("{p}", Math.round(w.probability * 100)).replace("{s}", langName(res.language))
    : w.code === "asr_window"
      ? t("warn_window").replace("{s}", Math.round(w.seconds)).replace("{w}", Math.round(w.window_s))
      : t(w.found === "ar" ? "warn_ref_ar" : "warn_ref_latin"));
  warn.hidden = !msgs.length;
  warn.replaceChildren(...(msgs.length ? [el("b", { text: `${t("warning")}: ` }), ...msgs.map((m, i) => el("span", { text: (i ? " " : "") + m }))] : []));
  const note = $("#ref-note");
  note.replaceChildren(el("span", { text: res.has_reference ? t("ref_yes") : t("ref_no") }));
  $("#align-legend").hidden = !res.has_reference;
  const dir = res.language === "ar" ? "rtl" : "ltr";
  const wrap = $("#versions");
  wrap.replaceChildren();
  const base = res.versions.find((v) => v.key === "original");
  const ours = res.versions.find((v) => isOurs(v.key));
  const rest = res.versions.filter((v) => v !== ours);
  const group = (title, note) => el("div", { class: "group-label" }, title, note ? el("span", { text: note }) : null);
  if (ours) {
    wrap.append(group(t("sec_ours"), t(res.language === "ar" ? "ours_note_ar" : "ours_note_en")),
      versionCard(ours, base, dir, true));
  }
  if (rest.length) {
    wrap.append(group(t("sec_base"), t("base_note")),
      el("div", { class: "base-grid" }, rest.map((v) => versionCard(v, base, dir, false))));
  }
}

// Web-app loop guard (src/asr_guard.py): the recognizer repeated itself, so it was decoded once more.
function repetitionNote(rep, dir) {
  if (!rep || !rep.detected) return null;
  const fp = rep.first_pass || {};
  const box = el("div", { class: "rep-note", role: "status" },
    el("div", { class: "rep-head" },
      el("strong", { text: t("rep_detected") }),
      rep.retried ? el("span", { class: "rep-badge", text: t("rep_badge") }) : null),
    el("p", { text: rep.retried ? (rep.retry_still_looped ? t("rep_still") : t("rep_retry")) : t("rep_none") }));
  if (rep.retried && rep.first_pass_text) {
    box.append(el("details", {},
      el("summary", {}, `${t("rep_first")} `,
        el("bdi", { dir: "ltr", text: `×${fp.max_repeats ?? "?"} · ratio ${fp.compression_ratio ?? "?"}` })),
      el("p", { class: "rep-first", dir, text: rep.first_pass_text })));
  }
  return box;
}

function versionCard(v, base, dir, featured) {
  const name = v.key === "original" ? t("v_original") : methodLabel(v.key);
  const colorVar = SERIES_VAR[v.key] || "--s1";
  const side = el("div", { class: "track-side" },
    el("div", { class: "track-name" }, el("span", { class: "swatch" }), el("h3", { text: name })),
    v.asr ? el("span", { class: "asr-tag", text: v.asr }) : null);
  if (v.wer != null) {
    const cls = v.key !== "original" && base?.wer != null ? (v.wer < base.wer ? "good" : v.wer > base.wer ? "bad" : "") : "";
    side.append(el("div", { class: "track-score" },
      el("span", { class: `score ${cls}`, dir: "ltr", text: fmtPct(v.wer) }), el("span", { class: "score-label", text: t("wer") })),
    el("div", { class: "track-cer" }, `${t("cer")} `, el("bdi", { dir: "ltr", text: fmtPct(v.cer) })));
    if (featured && base?.wer != null) {
      const d = (v.wer - base.wer) * 100;
      const dc = d < -0.05 ? "good" : d > 0.05 ? "bad" : "";
      side.append(el("div", { class: `delta ${dc}` },
        el("b", { dir: "ltr", text: dc ? `${d < 0 ? "−" : "+"}${Math.abs(d).toFixed(1)}` : "0.0" }), el("span", { text: t("d_vs") })));
    }
  }
  const main = el("div", { class: "track-main" },
    wavePlayer(v.audio_url, colorVar, name),
    repetitionNote(v.repetition, dir),
    el("p", { class: "transcript", dir, text: v.transcript || "—" }),
    el("div", { class: "timing" },
      el("span", { text: `${t("enh_time")} ${(v.enhancement_time_s ?? 0).toFixed(2)} ${t("seconds")}` }),
      el("span", { text: `${t("asr_time")} ${v.asr_time_s == null ? "–" : v.asr_time_s.toFixed(2)} ${t("seconds")}` })));
  if (v.alignment) main.append(el("div", { class: "align-label", text: t("alignment") }), renderAlignment(v.alignment, dir));
  return el("article", { class: `version${featured ? " featured" : ""}`, style: `--vc:var(${colorVar})` }, side, main);
}

// ------------------------------------------------------------------ hero: noisy -> clean sweep
// An illustration, not data: a synthetic utterance whose noisy part turns clean as the scan line passes.
function heroWave() {
  const c = $("#hero-wave");
  if (!c) return;
  const N = 210;
  let seed = 11;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const sylls = [[.06, .018, .55], [.11, .022, .95], [.17, .02, .7], [.27, .026, 1], [.33, .018, .6], [.39, .024, .88],
    [.52, .02, .5], [.57, .026, .97], [.63, .02, .72], [.74, .024, .84], [.8, .028, 1], [.86, .02, .62], [.93, .018, .45]];
  const speech = new Float32Array(N), noisy = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const x = i / N;
    let e = 0;
    for (const [m, w, h] of sylls) e += h * Math.exp(-((x - m) ** 2) / (2 * w * w));
    speech[i] = Math.min(1, e) * (0.62 + 0.38 * Math.abs(Math.sin(i * 2.3) * Math.cos(i * 0.41)));
    noisy[i] = Math.min(1, speech[i] * 0.8 + 0.16 + 0.34 * rand());
  }
  let split = reduceMotion ? 0.44 : 1;
  const draw = () => {
    const w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const padX = 22, axisH = 18, top = 26, bottom = h - axisH - 6;
    const mid = (top + bottom) / 2, amp = (bottom - top) / 2;
    const slot = (w - 2 * padX) / N, bw = Math.max(1.5, slot * 0.58);
    const sx = padX + split * (w - 2 * padX);

    // centre line + time ticks
    ctx.fillStyle = "rgba(160,180,215,.16)";
    ctx.fillRect(padX, Math.round(mid), w - 2 * padX, 1);
    for (let k = 0; k <= 20; k++) {
      const x = Math.round(padX + (k / 20) * (w - 2 * padX));
      ctx.fillStyle = k % 5 === 0 ? "rgba(160,180,215,.38)" : "rgba(160,180,215,.16)";
      ctx.fillRect(x, h - axisH, 1, k % 5 === 0 ? 7 : 4);
    }

    const grad = ctx.createLinearGradient(0, top, 0, bottom);
    grad.addColorStop(0, "#6f8cff"); grad.addColorStop(0.5, "#b4c3ff"); grad.addColorStop(1, "#6f8cff");
    const bar = (x, y, bwid, bh) => {
      if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(x, y, bwid, bh, Math.min(bwid / 2, 2)); ctx.fill(); } else ctx.fillRect(x, y, bwid, bh);
    };
    for (let i = 0; i < N; i++) {
      const x = padX + i * slot + (slot - bw) / 2;
      const clean = x >= sx;
      const v = clean ? speech[i] : noisy[i];
      const bh = Math.max(2, v * amp * 0.92);
      ctx.fillStyle = clean ? grad : `rgba(110,124,148,${0.55 + 0.35 * noisy[i]})`;
      bar(x, mid - bh, bw, bh * 2);
    }

    // scan line with glow and model tag
    const glow = ctx.createLinearGradient(sx - 70, 0, sx, 0);
    glow.addColorStop(0, "rgba(111,140,255,0)"); glow.addColorStop(1, "rgba(111,140,255,.26)");
    ctx.fillStyle = glow; ctx.fillRect(sx - 70, top - 6, 70, bottom - top + 12);
    ctx.fillStyle = "#b4c3ff"; ctx.fillRect(sx - 1, top - 4, 2, bottom - top + 8);
    ctx.font = '600 11px "Instrument Sans", system-ui, sans-serif';
    const label = "ClearSpeechNet";
    const tw = ctx.measureText(label).width + 16;
    const lx = Math.min(w - padX - tw, Math.max(padX, sx - tw / 2)), ly = bottom - 2;
    ctx.fillStyle = "#3358e6";
    if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(lx, ly - 2, tw, 20, 10); ctx.fill(); } else ctx.fillRect(lx, ly - 2, tw, 20);
    ctx.fillStyle = "#fff"; ctx.textBaseline = "middle"; ctx.fillText(label, lx + 8, ly + 8);
  };
  new ResizeObserver(draw).observe(c);
  if (!reduceMotion) {
    const t0 = performance.now();
    const ease = (x) => 1 - Math.pow(1 - x, 3);
    const step = (now) => { const k = Math.min(1, (now - t0) / 2000); split = 1 - 0.56 * ease(k); draw(); if (k < 1) requestAnimationFrame(step); };
    setTimeout(() => requestAnimationFrame(step), 300);
  }
  draw();
  if (document.fonts) document.fonts.ready.then(draw);
}

// hero call-to-action: scroll to the studio instead of changing the route
$("#cta-try").addEventListener("click", (e) => {
  e.preventDefault();
  $("#try-form").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  setTimeout(() => $("#dropzone").focus?.(), 400);
});

// ------------------------------------------------------------------ RESULTS
let runsLoaded = false;
let report = null;
let examples = null;
let exShown = 6;
let exCond = "snr0";

async function loadRuns() {
  runsLoaded = true;
  const status = $("#res-status");
  try {
    const runs = (await api("/api/runs")).filter((r) => r.has_report);
    const sel = $("#run-select");
    sel.replaceChildren(...runs.map((r) => el("option", { value: r.name, text: r.timestamp ? `${r.name} · ${r.timestamp.slice(0, 10)}` : r.name })));
    if (!runs.length) { setStatus(status, t("no_runs"), true); $("#res-body").hidden = true; return; }
    await loadReport();
  } catch (err) { runsLoaded = false; setStatus(status, err.message, true); }
}

async function loadReport() {
  const run = $("#run-select").value;
  const lang = segValue($("#res-lang"));
  const part = segValue($("#res-part"));
  const body = $("#res-body");
  body.classList.add("loading-dim");
  try {
    const [rep, ex] = await Promise.all([
      api(`/api/runs/${encodeURIComponent(run)}/report?language=${lang}&part=${part}`),
      api(`/api/runs/${encodeURIComponent(run)}/examples?language=${lang}&part=${part}&condition=${exCond}`),
    ]);
    report = onlyShown(rep); examples = ex; exShown = 6;
    setStatus($("#res-status"), "");
    body.hidden = false;
    renderReport();
  } catch (err) { setStatus($("#res-status"), err.message, true); }
  finally { body.classList.remove("loading-dim"); }
}
$("#run-select").addEventListener("change", loadReport);
segmented($("#res-lang"), loadReport);
segmented($("#res-part"), loadReport);

const summaryRow = (cond, method) => report.summary.find((r) => r.condition === cond && r.method === method);

function renderReport() {
  renderKpis();
  renderChart();
  renderChartTable();
  renderComparisons();
  renderTarget();
  renderNoise();
  renderExamples();
}

function kpi(label, value, foot) {
  return el("div", { class: "kpi" }, el("div", { class: "k-label", text: label }),
    el("div", { class: "k-value" }, value), el("div", { class: "k-foot" }, foot));
}
const statusIcon = (ok) => {
  const s = svgEl("svg", { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "3", "aria-hidden": "true" });
  s.append(svgEl("path", { d: ok ? "M5 12l5 5 9-10" : "M6 6l12 12M18 6L6 18" }));
  return s;
};

function renderKpis() {
  const clean = summaryRow("clean", "none");
  const zero = summaryRow("snr0", "none");
  const atZero = report.comparisons.filter((c) => c.condition === "snr0");
  const best = atZero.reduce((a, b) => (a == null || b.relative_wer_reduction > a.relative_wer_reduction ? b : a), null);
  const met = report.target.filter((x) => x.meets_10pct_target);
  const isTest = report.part === "test";
  $("#kpis").replaceChildren(
    kpi(t("k_clean"), fmtPct(clean?.wer), clean ? `${t("ci")}: ${fmtPct(clean.wer_ci_low)}–${fmtPct(clean.wer_ci_high)}` : ""),
    kpi(t("k_zero"), fmtPct(zero?.wer), clean && zero ? `+${((zero.wer - clean.wer) * 100).toFixed(1)} ${t("vs_clean")}` : ""),
    kpi(t("k_best"), best ? fmtSigned(best.relative_wer_reduction) : "–",
      best ? `${methodLabel(best.method)} · ${best.relative_wer_reduction > 0 ? t("rel_change_note") : t("none_help")}` : ""),
    kpi(t("k_target"),
      el("span", { class: `status-pill ${met.length ? "good" : "bad"}` }, statusIcon(met.length > 0), met.length ? t("met") : t("not_met")),
      `${met.length}/${report.target.length} ${t("methods_met")} · ${isTest ? t("on_test") : t("dev_check")}`),
  );
  const ds = report.dataset ? `${report.dataset} · ${report.n_utterances} ${t("utterances")} · ${report.audio_minutes?.toFixed(1)} ${t("minutes")}` : "";
  $("#chart-sub").textContent = `${t("chart_sub")} ${ds}`;
}

function markerPath(shape, x, y, r) {
  if (shape === "square") return `M${x - r},${y - r}h${2 * r}v${2 * r}h${-2 * r}z`;
  if (shape === "triangle") return `M${x},${y - r * 1.2}L${x + r * 1.15},${y + r * 0.9}L${x - r * 1.15},${y + r * 0.9}z`;
  if (shape === "plus") { const a = r * 0.45, b = r * 1.25; return `M${x - a},${y - b}h${2 * a}v${b - a}h${b - a}v${2 * a}h${a - b}v${b - a}h${-2 * a}v${a - b}h${a - b}v${-2 * a}h${b - a}z`; }
  if (shape === "triangleDown") return `M${x},${y + r * 1.2}L${x + r * 1.15},${y - r * 0.9}L${x - r * 1.15},${y - r * 0.9}z`;
  if (shape === "diamond") return `M${x},${y - r * 1.3}L${x + r * 1.3},${y}L${x},${y + r * 1.3}L${x - r * 1.3},${y}z`;
  return `M${x - r},${y}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
}

function renderChart() {
  if (!report || $("#page-results").hidden) return;
  const box = $("#chart");
  const conds = CONDITIONS.filter((c) => report.summary.some((r) => r.condition === c));
  const methods = METHODS.filter((m) => report.summary.some((r) => r.method === m));
  const legend = $("#chart-legend");
  const drawOrder = methods.filter((x) => !isOurs(x)).concat(methods.filter(isOurs));
  legend.replaceChildren(...methods.map((m) => el("span", {}, keyLine(m), methodLabel(m))));

  const W = Math.max(300, box.clientWidth || 600);
  const H = 300;
  const direct = W >= 640;
  const m = { top: 14, right: direct ? 215 : 14, bottom: 34, left: 46 };
  const iw = W - m.left - m.right, ih = H - m.top - m.bottom;
  const maxV = Math.max(...report.summary.map((r) => r.wer_ci_high ?? r.wer)) * 100;
  const step = maxV > 60 ? 20 : maxV > 30 ? 10 : 5;
  const yMax = Math.ceil(maxV / step) * step;
  const xs = (i) => m.left + (conds.length === 1 ? iw / 2 : (i / (conds.length - 1)) * iw * 0.92 + iw * 0.04);
  const ys = (v) => m.top + ih - (v * 100 / yMax) * ih;
  const svg = svgEl("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${t("chart_title")}` });
  const grid = svgEl("g", { class: "grid" });
  for (let v = 0; v <= yMax; v += step) {
    const y = m.top + ih - (v / yMax) * ih;
    grid.append(svgEl("line", { x1: m.left, x2: m.left + iw, y1: y, y2: y }));
    const lab = svgEl("text", { x: m.left - 8, y: y + 4, "text-anchor": "end" });
    lab.textContent = `${v}%`;
    grid.append(lab);
  }
  svg.append(grid);
  conds.forEach((c, i) => {
    const lab = svgEl("text", { x: xs(i), y: H - 10, "text-anchor": "middle" });
    lab.textContent = condLabel(c);
    svg.append(lab);
  });
  svg.append(svgEl("line", { class: "axis-line", x1: m.left, x2: m.left + iw, y1: m.top + ih, y2: m.top + ih }));

  const surface = cssVar("--surface");
  const ends = [];
  drawOrder.forEach((meth) => {
    const k = methods.indexOf(meth);
    const color = cssVar(SERIES_VAR[meth]);
    const dodge = (k - (methods.length - 1) / 2) * 5;
    const pts = conds.map((c, i) => ({ r: summaryRow(c, meth), x: xs(i) + dodge })).filter((p) => p.r);
    const g = svgEl("g");
    pts.forEach(({ r, x }) => {
      if (r.wer_ci_low == null) return;
      const y1 = ys(r.wer_ci_low), y2 = ys(r.wer_ci_high);
      g.append(svgEl("path", { d: `M${x},${y1}V${y2}M${x - 3},${y1}h6M${x - 3},${y2}h6`, stroke: color, "stroke-width": 1, opacity: 0.55, fill: "none" }));
    });
    g.append(svgEl("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${p.x},${ys(p.r.wer)}`).join(""), stroke: color, "stroke-width": isOurs(meth) ? 3 : 1.75, fill: "none", "stroke-linejoin": "round", "stroke-linecap": "round" }));
    pts.forEach(({ r, x }) => g.append(svgEl("path", { d: markerPath(MARKERS[meth], x, ys(r.wer), 4.5), fill: color, stroke: surface, "stroke-width": 2 })));
    svg.append(g);
    const last = pts[pts.length - 1];
    if (last) ends.push({ meth, color, y: ys(last.r.wer), x: last.x, v: last.r.wer });
  });
  if (direct) {
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
    ends.forEach((e) => {
      const tx = svgEl("text", { x: m.left + iw + 14, y: e.y + 4, class: "end-label", "font-weight": isOurs(e.meth) ? 600 : 400 });
      tx.textContent = `${methodLabel(e.meth)} ${fmtPct(e.v)}`;
      svg.append(tx);
    });
  }

  // hover layer: crosshair snaps to the nearest condition; tooltip lists every series
  const cross = svgEl("line", { class: "crosshair", y1: m.top, y2: m.top + ih, visibility: "hidden" });
  svg.append(cross);
  const hit = svgEl("rect", { x: m.left, y: m.top, width: iw, height: ih, fill: "transparent", tabindex: "0", "aria-label": t("chart_title") });
  svg.append(hit);
  const tip = el("div", { class: "tooltip", hidden: true });
  let active = -1;
  const show = (i) => {
    active = i;
    const x = xs(i);
    cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", { class: "tt-title", text: condLabel(conds[i]) }));
    methods.forEach((meth) => {
      const r = summaryRow(conds[i], meth);
      if (!r) return;
      tip.append(el("div", { class: "tt-row" }, el("i", { style: `background:var(${SERIES_VAR[meth]})` }),
        el("b", { text: fmtPct(r.wer) }), el("span", { text: `${methodLabel(meth)} · ${fmtPct(r.wer_ci_low)}–${fmtPct(r.wer_ci_high)}` })));
    });
    tip.hidden = false;
    const scale = box.clientWidth / W;
    const left = x * scale + 14;
    tip.style.left = `${Math.min(left, box.clientWidth - tip.offsetWidth - 4)}px`;
    tip.style.top = `${m.top * scale}px`;
  };
  const hide = () => { active = -1; cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
  hit.addEventListener("pointermove", (e) => {
    const rect = svg.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    let best = 0;
    conds.forEach((_, i) => { if (Math.abs(xs(i) - px) < Math.abs(xs(best) - px)) best = i; });
    show(best);
  });
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("focus", () => show(0));
  hit.addEventListener("blur", hide);
  hit.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { show(Math.min(conds.length - 1, active + 1)); e.preventDefault(); }
    if (e.key === "ArrowLeft") { show(Math.max(0, active - 1)); e.preventDefault(); }
    if (e.key === "Escape") hide();
  });
  box.replaceChildren(svg, tip);
}
new ResizeObserver(() => report && renderChart()).observe($("#chart"));

function table(headers, rows) {
  return el("table", {},
    el("thead", {}, el("tr", {}, headers.map((h) => el("th", { class: h.num ? "num" : null, text: h.label })))),
    el("tbody", {}, rows));
}

function renderChartTable() {
  const conds = CONDITIONS.filter((c) => report.summary.some((r) => r.condition === c));
  const methods = METHODS.filter((m) => report.summary.some((r) => r.method === m));
  const rows = conds.map((c) => el("tr", {}, el("td", { text: condLabel(c) }),
    methods.map((m) => { const r = summaryRow(c, m); return el("td", { class: "num", text: r ? `${fmtPct(r.wer)} (${fmtPct(r.wer_ci_low)}–${fmtPct(r.wer_ci_high)})` : "–" }); })));
  $("#chart-table").replaceChildren(table([{ label: t("condition") }, ...methods.map((m) => ({ label: methodLabel(m), num: true }))], rows));
}
$("#chart-table-toggle").addEventListener("click", () => {
  const tbl = $("#chart-table");
  tbl.hidden = !tbl.hidden;
  $("#chart").hidden = !tbl.hidden;
  $("#chart-legend").hidden = !tbl.hidden;
  $("#chart-table-toggle").textContent = tbl.hidden ? t("show_table") : t("show_chart");
  if (tbl.hidden) renderChart();
});

function forest(lo, v, hi, dmin, dmax, method) {
  const W = 120, H = 18, pad = 6;
  const sx = (x) => pad + ((x - dmin) / (dmax - dmin || 1)) * (W - 2 * pad);
  const s = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true", style: "direction:ltr;display:block" });
  s.append(svgEl("line", { x1: sx(0), x2: sx(0), y1: 1, y2: H - 1, stroke: cssVar("--line-strong"), "stroke-dasharray": "2 2" }));
  if (lo != null && hi != null) s.append(svgEl("line", { x1: sx(lo), x2: sx(hi), y1: H / 2, y2: H / 2, stroke: cssVar(SERIES_VAR[method]), "stroke-width": 2, "stroke-linecap": "round" }));
  if (v != null) s.append(svgEl("circle", { cx: sx(v), cy: H / 2, r: 4.5, fill: cssVar(SERIES_VAR[method]), stroke: cssVar("--surface"), "stroke-width": 2 }));
  return s;
}

function renderComparisons() {
  const rows = report.comparisons.slice().sort((a, b) =>
    CONDITIONS.indexOf(a.condition) - CONDITIONS.indexOf(b.condition) || METHODS.indexOf(a.method) - METHODS.indexOf(b.method));
  const clip = (x) => Math.max(-1, Math.min(1, x));
  const vals = rows.flatMap((r) => [r.relative_wer_reduction_ci_low, r.relative_wer_reduction_ci_high]).filter((x) => x != null).map(clip);
  const dmin = Math.min(0, ...vals), dmax = Math.max(0, ...vals);
  $("#cmp-table").replaceChildren(table(
    [{ label: t("condition") }, { label: t("method") }, { label: t("rel_change"), num: true }, { label: t("ci") }],
    rows.map((r) => {
      const v = r.relative_wer_reduction;
      return el("tr", { class: isOurs(r.method) ? "is-ours" : null },
        el("td", { text: condLabel(r.condition) }),
        el("td", { class: "nowrap" }, keyLine(r.method), methodLabel(r.method)),
        el("td", { class: `num ${v > 0 ? "pos" : v < 0 ? "neg" : ""}`, text: fmtSigned(v) }),
        el("td", { title: `${fmtSigned(r.relative_wer_reduction_ci_low, 0)} … ${fmtSigned(r.relative_wer_reduction_ci_high, 0)} · ${t("p_worse")} = ${r.p_system_not_better == null ? "–" : r.p_system_not_better.toFixed(2)}` },
          forest(r.relative_wer_reduction_ci_low != null ? clip(r.relative_wer_reduction_ci_low) : null, v != null ? clip(v) : null,
            r.relative_wer_reduction_ci_high != null ? clip(r.relative_wer_reduction_ci_high) : null, dmin, dmax, r.method),
          el("span", { class: "hint", text: `${fmtSigned(r.relative_wer_reduction_ci_low, 0)} … ${fmtSigned(r.relative_wer_reduction_ci_high, 0)}` })));
    })));
}

function renderTarget() {
  $("#target-table").replaceChildren(table(
    [{ label: t("method") }, { label: "10 dB", num: true }, { label: "0 dB", num: true }, { label: t("average"), num: true }, { label: t("status") }],
    report.target.map((r) => el("tr", { class: isOurs(r.method) ? "is-ours" : null },
      el("td", { class: "nowrap" }, keyLine(r.method), methodLabel(r.method)),
      el("td", { class: "num", text: fmtSigned(r.rel_wer_reduction_snr10) }),
      el("td", { class: "num", text: fmtSigned(r.rel_wer_reduction_snr0) }),
      el("td", { class: `num ${r.average > 0 ? "pos" : "neg"}`, text: fmtSigned(r.average) }),
      el("td", {}, el("span", { class: `status-pill ${r.meets_10pct_target ? "good" : "bad"}` }, statusIcon(r.meets_10pct_target),
        r.meets_10pct_target ? t("met") : t("not_met")))))));
}

function renderNoise() {
  const methods = METHODS.filter((m) => report.by_noise.some((r) => r.method === m));
  const keys = [];
  report.by_noise.forEach((r) => { const k = `${r.condition}|${r.noise_category}`; if (!keys.includes(k)) keys.push(k); });
  keys.sort((a, b) => CONDITIONS.indexOf(a.split("|")[0]) - CONDITIONS.indexOf(b.split("|")[0]) || a.localeCompare(b));
  $("#noise-table").replaceChildren(table(
    [{ label: t("condition") }, { label: t("category") }, ...methods.map((m) => ({ label: methodLabel(m), num: true }))],
    keys.map((k) => {
      const [c, cat] = k.split("|");
      return el("tr", {}, el("td", { text: condLabel(c) }), el("td", { text: cat.replace("_", " ") }),
        methods.map((m) => { const r = report.by_noise.find((x) => x.condition === c && x.noise_category === cat && x.method === m); return el("td", { class: "num", text: r ? fmtPct(r.wer) : "–" }); }));
    })));
}

function renderExamples() {
  const seg = $("#ex-cond");
  const conds = CONDITIONS.filter((c) => report.summary.some((r) => r.condition === c));
  seg.replaceChildren(...conds.map((c) => el("button", { type: "button", "data-value": c, "aria-pressed": String(c === exCond), text: condLabel(c) })));
  const dir = report.language === "ar" ? "rtl" : "ltr";
  const items = examples?.items || [];
  $("#examples").replaceChildren(...items.slice(0, exShown).map((it) => {
    const meta = [it.utterance_id, it.speaker_id ? `${t("speaker")} ${it.speaker_id}` : t("no_speaker"),
      it.noise_category !== "none" ? `${it.noise_category.replace("_", " ")} · ${it.noise_id}` : null].filter(Boolean).join(" · ");
    return el("div", { class: "example" },
      el("div", { class: "meta", text: meta }),
      el("div", { class: "ref", dir, text: it.reference }),
      METHODS.filter((m) => it.predictions[m]).map((m) => {
        const p = it.predictions[m];
        const base = it.predictions.none;
        const cls = m !== "none" && base ? (p.errors < base.errors ? "good" : p.errors > base.errors ? "bad" : "") : "";
        return el("div", { class: `pred${isOurs(m) ? " is-ours" : ""}` }, el("div", { class: "pred-name" }, keyLine(m), methodLabel(m)),
          el("div", { class: "pred-text", dir, text: p.text || "—" }),
          el("span", { class: `chip ${cls}`, text: `${t("wer")} ${fmtPct(p.wer, 0)}` }));
      }));
  }));
  const more = $("#ex-more");
  more.hidden = items.length <= exShown;
  more.textContent = `${t("more")} (${items.length - exShown})`;
}
segmented($("#ex-cond"), async (c) => {
  exCond = c;
  const run = $("#run-select").value;
  try {
    examples = await api(`/api/runs/${encodeURIComponent(run)}/examples?language=${report.language}&part=${report.part}&condition=${c}`);
    exShown = 6;
    renderExamples();
  } catch (err) { setStatus($("#res-status"), err.message, true); }
});
$("#ex-more").addEventListener("click", () => { exShown += 6; renderExamples(); });

// ------------------------------------------------------------------ HOW IT WORKS
let info = null;
async function loadInfo() {
  try { info = await api("/api/info"); renderHow(); } catch (err) {
    $("#flow").replaceChildren(el("div", { class: "status error", text: err.message }));
  }
}
const fact = (label, value) => el("span", { class: "fact" }, `${label}: `, el("b", { text: String(value) }));

function renderHow() {
  const L = info.languages;
  const auditOk = (lang) => info.dataset_audits[lang]?.separation_audit?.passed;
  const sg = info.spectral_gating;
  const step = (title, text, ...extra) => el("li", { class: "step" }, el("div", { class: "step-body" }, el("h3", { text: title }), el("p", { text }), ...extra));
  const branch = (m, desc, extra) => el("div", { class: `branch${isOurs(m) ? " is-ours" : ""}`, style: `--bc:var(${SERIES_VAR[m]})` }, el("b", { text: methodLabel(m) }), el("span", { text: desc }), extra ? el("div", { class: "hint", text: extra }) : null);
  const sgText = Object.entries(sg).map(([lang, v]) => `${lang.toUpperCase()}: ${v.params ? Object.entries(v.params).map(([k, x]) => `${k}=${x}`).join(", ") : "–"}`).join(" · ");
  const arNorm = info.normalization.ar || {};
  $("#flow").replaceChildren(
    step(t("s1_t"), t("s1_p"), el("div", { class: "facts" },
      Object.entries(L).map(([lang, v]) => fact(lang.toUpperCase(), `${v.dataset} (${v.dev_split} / ${v.test_split}), ${v.utterances_per_part} ${t("f_per_part").toLowerCase()}`)),
      fact(t("f_seed"), info.seed),
      Object.keys(L).map((lang) => fact(`${t("f_audit")} ${lang.toUpperCase()}`, auditOk(lang) ? t("passed") : t("failed"))))),
    step(t("s2_t"), t("s2_p"), el("div", { class: "facts" },
      fact(t("f_source"), info.noise.source), fact(t("f_categories"), info.noise.categories.join(", ")),
      fact(t("f_files"), info.noise.files_per_category_per_part),
      fact(t("f_audit"), info.noise.audit?.passed ? t("passed") : t("failed")))),
    step(t("s3_t"), t("s3_p"), el("div", { class: "facts" },
      fact(t("f_snrs"), `${t("c_clean")}, ${info.snrs_db.map((s) => `${s} dB`).join(", ")}`), fact(t("f_peak"), info.peak_limit))),
    step(t("s4_t"), t("s4_p"), el("div", { class: "branches" },
      branch("none", t("b_none")), branch("spectral_gating", t("b_sg"), `${t("f_tuned")}: ${sgText}`),
      branch("deepfilternet2", t("b_df"), info.deepfilternet2.model),
      branch("resample_control", t("b_rs"), `${info.resample_control.intermediate_sr / 1000} kHz`),
      branch("clearspeech_net", t("b_cs"), info.clearspeech_net?.available
        ? `${t("f_params")}: ${(info.clearspeech_net.parameters || 0).toLocaleString()} · ${t("f_hours")}: ${info.clearspeech_net.train_hours ?? "–"}`
          + (info.clearspeech_net.mask_floor ? ` · floor ${Object.entries(info.clearspeech_net.mask_floor).map(([k, v]) => `${k.toUpperCase()}=${v}`).join(", ")}` : "")
        : t("cs_missing")))),
    step(t("s5_t"), t("s5_p"), el("div", { class: "facts" },
      fact("Checkpoint", `whisper-${info.asr.model_name}`), fact(t("f_task"), info.asr.decoding.task),
      fact(t("f_lang"), Object.values(L).map((v) => v.whisper_language).join(" / ")),
      fact(t("f_temp"), info.asr.decoding.temperature), fact(t("f_beam"), info.asr.decoding.beam_size),
      fact(t("f_device"), info.device.gpu || t("cpu")),
      info.app_asr ? fact(t("f_ar_app"), info.app_asr.ours?.ar === "echo_ct"
        ? `ClearSpeech ASR (whisper-large-v3-turbo @${(info.app_asr.echo_ct.revision || "").slice(0, 8)} + LoRA r${info.app_asr.echo_ct.lora_rank})`
        : `whisper-${info.asr.model_name}`) : null,
      info.app_asr?.ours?.ar === "echo_ct" ? fact(t("f_window"), `${info.app_asr.echo_ct.window_s} s`) : null,
      info.app_asr?.ours?.ar === "echo_ct" ? fact(t("f_mgb3"), "30.53% (base 45.95%)") : null)),
    step(t("s6_t"), t("s6_p"), el("div", { class: "facts" },
      fact("EN", "NFKC · lower-case · punctuation · whitespace"),
      Object.entries(arNorm).map(([k, v]) => fact(`AR ${k.replaceAll("_", " ")}`, v ? t("on") : t("off"))))),
    step(t("s7_t"), t("s7_p"), el("div", { class: "facts" },
      fact("WER", "(S+D+I)/N"), fact(t("f_boot"), info.bootstrap_samples), fact("CI", "95%"))),
  );
  const check = () => { const s = svgEl("svg", { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "2.5", "aria-hidden": "true" }); s.append(svgEl("path", { d: "M5 12l5 5 9-10" })); return s; };
  $("#rules").replaceChildren(...["r1", "r2", "r3", "r4", "r5", "r6", "r7"].map((k) => el("div", { class: "rule" }, check(), el("span", { text: t(k) }))));
}

// ------------------------------------------------------------------ boot
applyI18n();
route();
heroWave();
// enable "our model" only when a trained checkpoint exists
(async () => {
  try {
    if (!info) info = await api("/api/info");
    const cs = info.clearspeech_net || {};
    if (cs.train_hours) $("#st-hours").textContent = `${Math.round(cs.train_hours)} h`;
    if (cs.parameters) $("#st-params").textContent = `${(cs.parameters / 1e6).toFixed(2)} M`;
    for (const [key, box, check, desc] of [["clearspeech_net", "#use-cs", "#cs-check", "#cs-desc"]]) {
      const ok = !!info[key]?.available;
      $(box).disabled = !ok;
      if (!ok) $(box).checked = false;
      $(check).classList.toggle("disabled", !ok);
      if (!ok) $(desc).dataset.i18n = "cs_missing";
    }
    applyI18n();
  } catch { /* server unreachable: shown on submit */ }
})();
