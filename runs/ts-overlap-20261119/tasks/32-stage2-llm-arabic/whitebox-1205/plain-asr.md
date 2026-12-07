# 白盒：普通识别两个回退的来源（第七轮 r7 vs 11.17）

只用已有评测输出和数据，CPU。脚本：`scripts/whitebox_blank_ar.py`、`whitebox_blank_flip.py`、`whitebox_ar_trainmatch.py`、`whitebox_es_asr.py`。原始输出：`/workspace/data/ts-overlap-20261119/task32-stage2/whitebox-1205/`（q1-out.txt、q1-flip.txt、q1c-out.txt、q2-out.txt、blank-audio-feats.json、blank-seg-table.tsv）。

## 结论

1. **空白层阿语输出不是"凭空冒出"，而是"本来就有输出的模糊段换了语种"。** r7 输出阿语的 176 段里，108 段（61%）在 11.17 上本来就输出了英文（90）或中文（17）等，只有 68 段（39%）是新冒出的。11.17 在空白层输出英文的 417 段里，22%（90 段）在 r7 变成阿语。阿语文本不少像对模糊声音的"音译"（推测，未听审），例如 The West 变成 الوست，Sesame nip 变成 سسم نف。
2. **这些段本来就不是安静的段，是"有声音但听不清"的段。** 输出阿语的段电平中位数 -27.5 dBFS，输出英/中的 -22.9，两边都不输出的 -37.5。电平 -30 dBFS 以上的 1,670 段里 r7 输出阿语占 6.5%，-50 dBFS 以下的 1,031 段里只有 2 段（0.2%），所以不是静音触发的。
3. **阿语输出的主要形态是短的常见口语套话，不是背训练句子。** 113/176 段不超过 2 个词，164/176 不超过 4 个词。只有 39 段（exact）/40 段（去标点）与保留的训练文本逐字相同，且几乎都来自 emilia2（39 段全部在 emilia2，其中 18 段只在 emilia2），更像是"模型学到了短而常见的阿语短句先验"，而不是记住了某几条（推测）。
4. **新增中文 52 段是同一个现象换了语种。** 这 52 段在第一轮阶段 2（noctx）里 38 段输出阿语，r5 起变成中文（42 段），r7 全部是中文（52/52）。阿语被压下去之后，同一批段泄漏到中文（"嗯""哈哈哈""好好好"）。
5. **这批段是稳定的"模糊集合"，不是随机波动。** r7 有输出的 657 段中，636 段在其他 6 个阶段 2 轮次里至少 5 轮也有输出；阶段 2 各轮任一输出过的段共 2326 段，r7 只剩 657。r7 的空音频数据修复已经把绝大部分压下去了，剩下的是每轮都输出的那批段，各轮只是换语种。
6. **西语涨 0.1 不是某一个来源或某几句，主要是三块叠加（粗略拆分，互有重叠）。** r7 比 11.17 多 281 个错误（14450 对 14169，我的口径；官方 14453 对 14172），对应 +0.104 pt，配对 bootstrap 95% 区间 [+0.043, +0.168]，不是噪声。拆开：
   - 阶段 1（只训编码器，没学阿语）已经 +115（占 41%），CV +119、FLEURS +56、MLS -60。
   - 西语句子被判成阿语标签：r7 有 30 句（全是 CV，占 CV 0.19%），r6 21 句，阶段 1 和 11.17 是 0 句。这 30 句 r7 错误 154/150 词，11.17 是 81，阶段 1 是 94；多出的 +73 占总增量 26%。输出是完全无关的阿语句子（见下表）。
   - 其余是 Spanish 标签句子上的分散替换：r7 比 11.17 在 Spanish 标签句子上 +193（其中阶段 1 已经 +100），主要是替换（S +158）和插入（I +95），不是删除（D +28）。没有大头单句：变差最多的 20 句合计只有 +116。
7. r7 对 r6 只多 97 个错误（+0.036 pt，区间 [-0.011, +0.082]，含 0）。r6→r7 的增量不显著，阶段 2 的累积代价主要在 r6 之前和阶段 1。

## Q1 空白层（GigaSpeech test，空参考，blank 层 4,678 段）

口径：照 `t34_nonspeech_gate.py`，"有输出"= `raw_text` 不以 `language None` 开头且 prediction 非空；语种取 `predicted_language`。9 个 run 都是同一 data_config 的 asr-benchmark（标签：r1117、stage1=t31-dialog-s30000、noctx/noctxlid/noctxasrce/noctxallspk=阶段 2 早期各轮、r5、r6、r7；早期各轮的轮次编号以目录名为准）。

### 各轮输出总数（分母 4,678）

| 模型 | 有输出 | 英 | 中 | 阿 |
|---|---|---|---|---|
| 11.17 | 577 | 417 | 156 | 0 |
| 阶段 1 | 542 | 369 | 170 | 0 |
| noctx（阶段 2 第一轮） | 2240 | 105 | 81 | 2052 |
| noctxlid | 834 | 217 | 142 | 473 |
| noctxasrce | 534 | 189 | 123 | 220 |
| noctxallspk | 961 | 251 | 177 | 528 |
| r5 | 1031 | 186 | 258 | 583 |
| r6 | 905 | 258 | 224 | 420 |
| r7 | 657 | 275 | 202 | 176 |

（11.17 另有 4 段西语；r7 另有 4 段西语。）

### Q1a 交叉表

r7 输出阿语的 176 段，在其他模型上的输出：

| 模型 | 无 | 英 | 中 | 阿 | 其他 |
|---|---|---|---|---|---|
| 11.17 | 68 | 90 | 17 | 0 | 1 |
| 阶段 1 | 76 | 85 | 15 | 0 | 0 |
| noctx | 0 | 0 | 0 | 176 | 0 |
| noctxlid | 1 | 1 | 0 | 174 | 0 |
| noctxasrce | 29 | 4 | 0 | 143 | 0 |
| noctxallspk | 0 | 3 | 0 | 172 | 1 |
| r5 | 0 | 0 | 0 | 176 | 0 |
| r6 | 0 | 12 | 0 | 164 | 0 |

全部 4,678 段，11.17 状态（行）对 r7 状态（列）：

| 11.17 \ r7 | 无 | 英 | 中 | 阿 | 其他 | 合计 |
|---|---|---|---|---|---|---|
| 无 | 3968 | 12 | 52 | 68 | 1 | 4101 |
| 英 | 39 | 258 | 29 | 90 | 1 | 417 |
| 中 | 14 | 5 | 120 | 17 | 0 | 156 |
| 其他（西） | 0 | 0 | 1 | 1 | 2 | 4 |

账：r7 657 − 11.17 577 = +80 = 新增 133（阿 68 / 中 52 / 英 12 / 其他 1）− 消失 53（英→无 39，中→无 14）。

结论：11.17 原来输出的 577 段里，108 段变成阿语（18.7%，108/577）；11.17 无输出的 4,101 段里只有 68 段（1.7%）新出阿语。也就是说阿语主要在"本来就有输出"的模糊段上抢走了语种，富集约 11 倍。阶段 1 对 r7 的交叉表几乎一样（阿语 176 段里阶段 1 有 100 段有输出）。

11.17/阶段 1 上的英文输出样例对应 r7 阿语输出（音译特征明显）：

| 11.17 | r7 |
|---|---|
| The West. | الوست. |
| Sesame nip. | سسم نف. |
| Hey Dick. | هيدا ك. |
| Pod. | خذ. |
| For us. | كوفي كوفي. |
| The. | أوكيه. |
| Vui, égo, sanus. | هو إيجو سانوفو. |

### Q1b 分组分布

三类片段（A：r7 输出阿语 176；B：r7 输出英/中 477；C：r7 和 11.17 都不输出 3,968；全部 4,678）。

来源（本测试集只有 POD 和 YOU，没有 AUD）：

| 组 | n | POD | YOU |
|---|---|---|---|
| A 阿 | 176 | 46（26%） | 130（74%） |
| B 英/中 | 477 | 287（60%） | 190（40%） |
| C 都无 | 3968 | 660（17%） | 3308（83%） |
| 全部 | 4678 | 1015（22%） | 3663（78%） |

按来源的输出率：POD 阿 4.5%（46/1015）、英/中 28.3%（287/1015）、11.17 32.4%（329/1015）；YOU 阿 3.5%（130/3663）、英/中 5.2%（190/3663）、11.17 6.8%（248/3663）。阿语输出率在两个来源间差别小（4.5% 对 3.5%），英/中输出集中在 POD，阿语不挑来源。

时长与电平（P10 / P50 / P90）：

| 组 | 时长 s | RMS dBFS | 峰值 dBFS | 帧比例>-40 dBFS |
|---|---|---|---|---|
| A 阿 | 0.79 / 1.87 / 7.32 | -37.5 / -27.5 / -19.0 | -20.4 / -10.6 / -2.8 | 0.26 / 0.82 / 1.00 |
| B 英/中 | 0.47 / 1.11 / 2.24 | -35.4 / -22.9 / -16.4 | -18.1 / -6.1 / -1.6 | 0.31 / 0.82 / 1.00 |
| C 都无 | 1.02 / 1.62 / 6.14 | -61.4 / -37.5 / -22.9 | -42.3 / -21.9 / -6.6 | 0.00 / 0.45 / 1.00 |
| D 新增中文 | 0.54 / 1.58 / 4.17 | -38.6 / -27.1 / -20.6 | -20.4 / -9.8 / -3.1 | 0.13 / 0.89 / 1.00 |
| A 的子集：11.17 无输出的 68 段 | 1.06 / 2.93 / 9.11 | -38.2 / -25.8 / -19.2 | -21.1 / -10.4 / -3.4 | 0.19 / 0.96 / 1.00 |

按时长，阿语输出率基本平坦，英/中随时长陡降（分母为该箱 blank 段数）：

| 时长 s | n | r7 阿 | r7 英/中 | 11.17 有输出 |
|---|---|---|---|---|
| 0–0.5 | 121 | 5.8% | 45.5% | 47.1% |
| 0.5–1 | 281 | 7.8% | 45.6% | 53.7% |
| 1–2 | 2601 | 2.5% | 8.8% | 10.3% |
| 2–3 | 644 | 4.2% | 6.4% | 9.0% |
| 3–5 | 448 | 4.9% | 3.8% | 5.4% |
| 5–10 | 397 | 6.3% | 1.8% | 3.5% |
| 10+ | 183 | 3.8% | 0.0% | 1.6% |

按电平（RMS dBFS）：

| 电平 | n | r7 阿 | r7 英/中 | 11.17 有输出 |
|---|---|---|---|---|
| < -70 | 143 | 0 | 0 | 0 |
| -70..-60 | 352 | 0 | 0.6% | 0.6% |
| -60..-50 | 536 | 0.4% | 1.3% | 2.2% |
| -50..-40 | 774 | 1.0% | 2.7% | 3.9% |
| -40..-30 | 1203 | 4.7% | 5.5% | 7.9% |
| > -30 | 1670 | 6.5% | 22.8% | 26.2% |

读法：阿语段和英/中段一样，都是"有声音"的段（-50 dBFS 以上帧占多数），不是静音或底噪。差别是：英/中输出集中在短（<1 s）、响、POD 的段（也就是被切碎的真实短语音或笑声），阿语输出更均匀，长段（≥3 s）上阿语比英/中多（5–10 s：阿 6.3% 对英/中 1.8%）。这符合"阿语模式在长一点的模糊/外语/背景人声段上抢输出"。

### Q1c 阿语文本

- 长度：字符数 P10/P50/P90 = 6 / 10 / 21（最大 340）；词数 P10/P50/P90 = 1 / 2 / 4（最大 59）；≤2 词 113 段，≤4 词 164 段，≥10 词 3 段。
- 最常见文本（出现次数）：الله يرحمه. 6、الله أكبر. 3、الله يهديك. 2、ومن ثم. 2，其余各 1 次；176 段共 167 种文本。
- 与保留训练文本逐字相同的段（保留 = `clean.pass` 为真且不在 r7 排除清单）：exact 39 段、30 种文本；去标点/变音符后 40 段。

| 训练来源 | 训练行数 | exact 匹配段 | 匹配文本种数 | 匹配的训练行数 | 去标点匹配段 |
|---|---|---|---|---|---|
| emilia2 | 10,366,492 | 39 | 30 | 2,758 | 40 |
| masc | 791,902 | 17 | 10 | 502 | 20 |
| opendatalab_multilingual | 345,656 | 17 | 9 | 468 | 17 |
| yodas_ar | 73,278 | 8 | 5 | 24 | 8 |
| mgb2 | 352,186 | 0 | 0 | 0 | 0 |
| fleurs_ar | 2,088 | 0 | 0 | 0 | 0 |
| common_voice_ar | 32,353 | 0 | 0 | 0 | 4 |

39 段全部在 emilia2 里有同文本；只有 emilia2 的 18 段，和 masc / opendatalab / yodas 同时有的 21 段。被命中的文本都是极常见短句（如 ومن ثم. 在 emilia2 有 486 行，الله أكبر. 在 emilia2/opendatalab/masc 各 174/149/142 行）。没匹配上的 136 段也是短句，所以不是记忆单条，是"短而常见的阿语口语短句"的先验。（yodas 命中行很少，不是主因。）

### Q1d 新增中文 52 段

- 11.17 无输出、r7 输出中文的 52 段，在各轮的输出：阶段 1 中文 17、无 35；noctx 阿 38、中 10、无 4；noctxlid 阿 19、中 22、无 11；noctxasrce 阿 5、中 17、无 30；noctxallspk 中 36、阿 14、无 2；r5 中 42、阿 10；r6 中 39、阿 10、英 1、无 2；r7 中 52。
- 文本：嗯。6、哈哈哈。3、好好好。3、对。2、他。2、呵呵呵呵。2，另有 哈哈哈哈、哦哦哦哦哦哦哦哦哦哦、唉、对啊、你去 等，多数是语气词、笑声。
- 电平/时长与阿语组相近（RMS 中位数 -27.1 dBFS，时长中位数 1.58 s，POD 14/YOU 38），也是有声音的段。
- 11.17 输出中文的 156 段里，r7 仍输出中文的 120 段，变阿语 17、变英 5、变无 14。
- 解读：r6→r7（移除阿语笑声/短句/事件训练行、中文笑声行）后，r6 输出阿语的 420 段里 167 段变无、48 段变英、40 段变中；也就是压掉的阿语输出一部分泄漏进了中文和英文。

### 稳定性（阶段 2 各轮）

- r7 有输出的 657 段：在 noctx…r6 这 6 轮里被输出 6 轮的 515 段、5 轮的 121 段，≤4 轮的只有 21 段。
- r7 不输出的 4,021 段：在 6 轮里被输出 0 轮的 2,352 段、1 轮 1,268 段；≥5 轮的 139 段。
- 657 段里 318 段在阶段 2 各轮出现过 ≥2 种语种（语种在翻）。
- r6 的阿语输出 420 段里：r7 仍阿 164、变无 167、变英 48、变中 40。

## Q2 西语普通识别（es-asr，19,193 句，269,555 参考词）

口径：用 amphion-eval 的 `tokenize_text` + `edit_distance` 逐句对齐，全量 11.17 错误 14169（官方 14172，差 3 个词级别归一化细节，不影响结论）。

### 按来源

| 来源 | 句数 | 词数 | 11.17 | 阶段 1 | r6 | r7 | r7−11.17 |
|---|---|---|---|---|---|---|---|
| ALL | 19193 | 269555 | 14169（5.256%） | 14284（5.299%） | 14353（5.325%） | 14450（5.361%） | +281 |
| CV | 15900 | 157732 | 8513（5.397%） | 8632 | 8631 | 8697（5.514%） | +184 |
| FLEURS | 908 | 23323 | 987（4.232%） | 1043 | 1048 | 1038（4.451%） | +51 |
| MLS | 2385 | 88500 | 4669（5.276%） | 4609 | 4674 | 4715（5.328%） | +46 |

r7−11.17 = S +158、D +28、I +95（全量）。CV：S +116 / D +13 / I +55；FLEURS：S +35 / D −4 / I +20；MLS：S +7 / D +19 / I +20。贡献来源：CV 占 65%（184/281），但 CV 也占词数 59%；各来源的相对涨幅 CV +2.2%、FLEURS +5.2%、MLS +1.0%。

### 逐级累积（相对 11.17 的错误增量）

阶段 1 +115（CV +119、FLEURS +56、MLS −60）→ r6 +184 → r7 +281。r7 相对 r6 +97（CV +66、FLEURS −10、MLS +41）。

### 语种标签非 Spanish 的句子

| 模型 | 非 Spanish 标签句数 | 构成 | 这些句子的错误 | 同样句子在 11.17 上 |
|---|---|---|---|---|
| 11.17 | 36 | 英 31、空 4、中 1 | 63 | 63 |
| 阶段 1 | 41 | 英 35、空 4、中 2 | 94 | 79 |
| r6 | 61 | 英 34、阿 21、空 4、中 2 | 218 | 147 |
| r7 | 71 | 英 34、阿 30、空 5、中 2 | 256 | 168 |

r7 的非 Spanish 标签句子占全部错误 1.8%（256/14450），相对 11.17 多出的 88 个错误占总增量 31%。其中 Arabic 标签 30 句（全是 CV）：r7 错误 154/150 参考词，11.17 81、阶段 1 94、r6 136，增量 +73（占 26%）。去掉所有非 Spanish 标签句子后，r7−11.17 = +193，对应 +0.072 pt（剩下的主要是 Spanish 标签句子上的替换增加，其中阶段 1 已经 +100）。

按 r7 标签分解的增量：Spanish 19,122 句 +193；English 34 句 +16；Arabic 30 句 +73；其他 7 句 −1。

### 空输出

11.17 / 阶段 1 / r6 都是 4 句空输出（32 个参考词），r7 是 5 句（45 个）。不是主因。

### 逐句分布

- r7 对 11.17：变差 1540 句（+2241），变好 1438 句（−1960），不变 16215 句；净 +281。变差最多的 20 句合计 +116；变化 ≥3 的 144 句合计 +526；变化绝对值 ≤2 的句子净 +82。增量是分散的小幅变差，不是少数灾难句。
- ≥5 个插入且比 11.17 差的句子只有 9 句，合计 +43，没有循环/过长输出。
- 按参考长度：0–4 词 +28（19.63%→22.23%），4–7 词 +35，7–10 词 +41，10–15 词 +96，15–25 词 +25，25 词以上 +56。各长度都变差，短句相对涨幅最大。
- r7 与 11.17 输出文本不同的有 4066 句；差异最常见的是 'a'/'y'/'de'/'en' 这类功能词的增删，以及 solo→sólo、asimismo→así mismo 之类的拼写形式（各 12–30 次）。

### 变差最多的 20 句（r7 对 11.17）

| id | 错误 11.17→r7 | 标签 | 参考 | 11.17 输出 | r7 输出 |
|---|---|---|---|---|---|
| 8306_8509_000007 (MLS) | 5→14 | Spanish | ninguno dende hoy ha de llevarme en la armada yo he sido man… | Y ninguno de hoy ha de llevarme en armada. Yo he sido manso… | Y ninguno de en de oye a de llevarme en armada. Yo he sido m… |
| common_voice_es_18383832 | 1→8 | Arabic | Cada cual sabe donde le aprieta el zapato. | Cada cual sabe dónde le aprieta el zapato. | كانت والدته تنتظره في الخارج. |
| common_voice_es_18581100 | 2→9 | Arabic | piti, si Vilma no quiere hacer el amor contigo | Piti, sí, Wilma no quiere hacer el amor contigo. | بيتي سيء المنظر عذرا أمك أنتي؟ |
| common_voice_es_19719312 | 3→10 | Spanish | Esa masa fermentada, se fríe en aceite formando anillos. | Esa mancha fermentada se cría de aceite, formando anillos. | Es a menudo cortada, se trilla de aceite por mando a niños. |
| common_voice_es_20066845 | 1→8 | Spanish | Cross, junto con el resto de supervivientes en "Decay", no s… | ¿Cuál junto con el resto de supervivientes en Decay no se sa… | ¿Qué fue lo que ocurrió junto con el resto de sus supervivie… |
| common_voice_es_18765777 | 6→12 | Arabic | la que sale el chico con la silla de ruedas. ¿ la tuya? | La que sale en el chico una ciudad de la actualidad. | لقد سالتني تجربة سيئة ذات أثر. |
| common_voice_es_19721717 | 6→12 | English | Wight participó en Royal Rumble, pero fue eliminado por Kane | White's party support George Hambly, pero fue eliminado por… | White's tactics are in Virgilian mode, but of very inferior… |
| common_voice_es_19744998 | 1→7 | Arabic | Hiller visitó a menudo Inglaterra. | Hecler visitó a menudo Inglaterra. | يكره بيت تار من نوعين من الدراجات. |
| common_voice_es_19767989 | 1→7 | Spanish | Es considerado un Apu, un tutelar, donde las plantas alucinó… | Es considerado un apu, un tutelar donde las plantas halucinó… | Es considerado un napa, junto a la lardón, donde las plantas… |
| common_voice_es_18353000 | 2→7 | Arabic | ¡ ella toda la vida con hombres, amito! | Ea toda la vida con hombres amitos. | أي تولى في ركنه رزامته. |
| common_voice_es_19339281 | 3→8 | Spanish | Tienes tres días para hacerlo. | Tiene estrechas para hacerlo. | Tiene una estrella de Sparrow a su lado. |
| common_voice_es_19693812 | 0→5 | Spanish | La falta de gol sentenció al club andaluz. | La falta de gol sentenció al club andaluz. | La Falca de Gol se encuentra en el club andaluz. |
| common_voice_es_19715690 | 2→7 | Spanish | Existe otra copia ms., sign. | Existe otra copia msc.coma sign | Existe otra copia m-s.coma-si-n-e punto. |
| common_voice_es_19770018 | 0→5 | Spanish | Si no fue su maestro al menos debieron haberse conocido. | Si no fue su maestro, al menos debieron haberse conocido. | Si no fue su maestro, al menos te vieron a verse conocidos. |
| common_voice_es_19943632 | 3→8 | Arabic | Fue filmada parcialmente en la provincia de Salta. | Fue fundada ocasionalmente en la provincia de Santa. | أو في مرض عظيم في المكرومين صير صاع. |
| common_voice_es_20233292 | 0→5 | Spanish | Mantiene asimismo contactos con personas de la izquierda ven… | Mantiene asimismo contactos con personas de la izquierda ven… | Mantiene de sí mismo contactos con personas de izquierda ven… |
| common_voice_es_20900518 | 0→5 | Spanish | Tiene la nariz cortada hasta los ojos y solo una oreja. | Tiene la nariz cortada hasta los ojos y solo una oreja. | Y en el anadisp cortada hasta los ojos, es solo una oreja. |
| common_voice_es_27075714 | 0→5 | Spanish | En teatro, protagonizó y dirigió "Me moriría si te fueras". | En teatro protagonizó y dirigió "Me moriría si te fueras". | En teatro protagonizó y dirigió memorias y teóreas. |
| fleurs_es_1730 | 2→7 | Spanish | Los autobuses parten de la estación entre distritos (al otro… | Los autobuses parten de la estación entre distritos al otro… | Los autobuses parten de la estación entre distritos al otro… |
| fleurs_es_1730_dup1（FLEURS 里与上一句同文的重复条目） | 2→7 | Spanish | 同上 | 同上 | 同上 |

（参考与输出前 60 字，超出处用 … 截断；完整输出见 `whitebox-1205/q2-out.txt`。）

## 对修法的含义

| 修法 | 证据支持/排除 | 依据 |
|---|---|---|
| 加阿语域非语音负样本（阿语播客/YouTube 背景人声、外语短语、笑声、语气词，目标为空） | **支持，优先级最高** | 阿语输出集中在"有声但听不清"的段（电平 -27.5 dBFS，不是静音），音译特征明显；r7 的空音频修复已把阿语 420→176（r6→r7），说明负样本方向有效；剩下 176 段在 r5/r6 里全是阿语输出，针对性补同类（尤其 ≥3 s 的长模糊段，阿语输出率 4–6% 而英/中只有 1–4%）。必须同时补中文和英文的同类负样本，否则泄漏换语种：r6→r7 阿语压掉 167+ 段后 48 段变英、40 段变中；新增中文 52 段在 noctx 轮 38 段是阿语。 |
| 对阶段 1 在非语音上做 KL | **部分支持，能管"新增"，管不了"换语种"** | 阶段 1 空白层输出 542 段（11.17 是 577），r7 新增的 133 段里 103 段在阶段 1 上无输出，所以把 r7 拉回阶段 1 的行为最多能挡掉这 103 段中的大部分。但 108 段"11.17/阶段 1 本来输出英/中、r7 换成阿语"的段，KL 目标本身就有输出，KL 不会让它变无输出，只可能把语种拉回英/中。门槛按有输出计数，这 108 段换语种不改变计数；超标的 +80 来自新增 133 − 消失 53。 |
| 解码时的置信度门控 | **证据不足，暂不推荐** | 本分析没有 token 概率，无法评估。侧证：阿语输出文本短（中位 2 词）、多为高频套话，门控阈值若按"阿语短句"设会误杀真实阿语短回答；要先在 predictions 里补 logprob 再判断。推测，需要新证据。 |
| 提高西语回放比例 | **部分支持，且只能解决一部分** | 阶段 1（没学阿语）已经 +115（41%）：说明有一块增量不是阿语引起的，回放比例解决不了，需要看阶段 1 编码器训练本身；阿语引起的部分：CV 上 30 句被判成阿语（+73，26%），这类是"语种混淆"，加西语回放/西语-阿语对比数据更直接，比泛泛提高回放比例更对症。其余 +93 是分散的 Spanish 标签句替换，各长度各来源都有（CV +2.2%、FLEURS +5.2%、MLS +1.0%），符合"整体回放不足"，但 r6→r7 只 +97（区间含 0），说明继续加西语比例的边际收益有限，别把西语门槛当成必须单独解决的问题。 |
| 把 r6→r7 的空音频数据修复当成无效 | **排除** | 空白层输出从 905 降到 657，阿语 420→176；只是离 11.17（577）还差 80。 |
| 在空白层只看"有输出计数"作为唯一指标 | **不够** | 108/176 的阿语输出是 11.17 本来就有输出的模糊段换语种，计数门槛看不到语种泄漏；评估时应同时报输出语种。 |
| 从训练文本里删短阿语套话行 | **证据弱** | 逐字匹配只有 39/176，主要在 emilia2，但不匹配的 136 段也是同类短句；只删命中的行不会改变分布性先验。若要做，应按"≤2 词 / 短时长 / 高频"批量降权，而不是按命中列表。推测。 |

## 局限

- 空白层没有人工标注，"模糊/有声"来自电平特征和文本音译观察，没有听审（按项目约定不再发起人工听审）。
- 逐字匹配只用了 `clean.pass`、r7 排除清单和 `text` 字段；`ts_scene_pool` 合成阿语数据和热词训练流没有单独匹配。
- Q2 的 token 口径与官方有 3 个错误的差距（14169 对 14172）。
- 早期阶段 2 各轮的"轮次"名按目录名标注，没有逐一核对其训练配置。
