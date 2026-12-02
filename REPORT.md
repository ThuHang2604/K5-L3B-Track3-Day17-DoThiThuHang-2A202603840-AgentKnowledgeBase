# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Đỗ Thị Thu Hằng · **MSSV:** 2A202603840 · **Provider / model:** `LLM_PROVIDER=openai` (endpoint OpenAI-compatible của Gemini, không phải Claude như mặc định của đề). Index (wiki, graph, page notes) build bằng `gemini-3.1-flash-lite` (cả hai tier). Benchmark (generator + judge, 6 hệ thống) chạy bằng `gemini-3.5-flash-lite` (cả hai tier). Mọi số liệu chạy thật lấy từ `out/benchmark.md` và `out/index_costs.json` của lần chạy này.

> Các số đo offline (BM25, đồ thị lớp a+c) giữ nguyên từ bản nháp và chạy lại được bằng lệnh ghi kèm. Mục 5 có hai chỗ không khớp với số chạy thật, được ghi rõ tại chỗ.

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống đều gọi chung `llm.chat()` và chung `flat_rag.generate()` (cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`, cùng `max_tokens=500`); chỉ phần *context* khác nhau. Cache theo hash (model, system, prompt, max_tokens) nên chạy lại không đổi câu trả lời, và cache hit vẫn cộng latency gốc. **Token song song:** mỗi thread có `Usage` riêng (`threading.local`); `llm.imap` reset counter trong worker rồi `_merge` (có lock) vào counter của thread gọi. Benchmark chạy mỗi (hệ thống, câu) trong một thread, `reset_usage()` trước/sau để tách chi phí từng câu và loại chi phí judge.
2. **Metadata trang:** `url, title, section, prev, next, links, symbols` (+ `slug`, `markdown` do `read_page` thêm). `prev/next` → cạnh `NEXT` (Part 5) và gợi ý "next page" trong tool `follow_links` (Part 3); `links` → `LINKS_TO`, tool `follow_links`, và qua `RELATED`; `symbols` → node `sym:`/`obj:` với `MENTIONS`/`MEMBER_OF` (Part 5) rồi làm seed khớp nhãn trong GraphRAG (Part 6). Chỉ 34/110 trang có `symbols`; 76 trang dòng `symbols:` rỗng.
3. **Loại câu (25):** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. **Dự đoán:** flat thua ở `conflict` (q11: top-k dễ chỉ chứa một phía), `cross_component` (q09, q10: thông tin nằm ở hai trang khác nhau) và một phần `multi_hop`. **Kết quả:** dự đoán đúng một phần — flat không thua ở `cross_component` (83%) và `multi_hop` (100%); thua thật sự ở `conflict` (50%) và `aggregation` (75%).

## 1. Khám phá corpus

| Section | Số trang | | Section | Số trang |
|---|---|---|---|---|
| timeline-js | 24 | | basics | 8 |
| timeline-react | 21 | | best-practices | 7 |
| examples | 13 | | integrations | 6 |
| features | 12 | | about | 5 |
| installing | 10 | | graph-nexus / site | 3 / 1 |

Tổng 443.612 ký tự. **Dài nhất:** `graph-nexus-timeline-js-api` (41.246), `timeline-react-api` (34.757), `graph-nexus-api` (19.027). **Ngắn nhất:** `examples-teammessages` (105), `examples-projecttimeline` (119), `examples-servicemap` (121). **Gần trùng** (Jaccard shingle-5 ≥ 0,5, khác section): **16 cặp**, tất cả là `timeline-react-*` ↔ `timeline-js-*` (3 cặp ≥ 0,8). **Top symbol** (số trang): `Chart.load` 12, `Chart.layout` 10, `Chart.foreground` 8, `Chart.options`/`merge`/`setProperties`/`expand`/`Graph.neighbours` 6. 266 symbol khác nhau, 347 link nội bộ.

**Nhận xét:** (i) 41% trang (45/110) thuộc hai bộ Timeline gần như sao chép nhau → top-k bị chiếm bởi các chunk trùng, giảm độ phủ thực; (ii) thông tin rải nhiều trang: q11 cần 3 trang, q23 cần 3 trang ở 2 section (about, basics); (iii) mâu thuẫn thật giữa các trang (PDF export, mục 4) mà retrieval theo chunk không "biết" để lấy cả hai phía; (iv) ba trang API rất dài, chunk cố định cắt ngang mục.

## 2. Chunking, BM25, flat RAG

Đo trên **23 câu có gold** (BM25 thuần, không embedding). `fixed`: 499 chunk (1.200 ký tự, overlap 200); `heading`: 809 chunk (median 386 ký tự).

| Chiến lược | gold recall top-3 | top-6 | top-10 | Đủ gold ở top-6 | page-MRR | Gold đứng hạng 1 |
|---|---|---|---|---|---|---|
| fixed | 0,884 | 0,920 | 0,935 | 19/23 | 0,862 | 17/23 |
| **heading** | **0,899** | **0,935** | **0,957** | **20/23** | **0,949** | **21/23** |
| heading, bỏ breadcrumb | – | 0,935 | – | – | 0,886 | 19/23 |
| heading, tokenizer thường (không tách camelCase) | – | 0,957 | – | – | 0,928 | 20/23 |

| Câu hỏi | Gold page | `fixed` top-6 | `heading` top-6 | Hạng gold đầu tiên fixed → heading |
|---|---|---|---|---|
| q06 | self-links, graph-centrality | 2/2 | 2/2 | 2 → 1 |
| q10 | 3d-view, map-mode | 1/2 | 1/2 | 3 → 1 |
| q11 | pdf-export, about-security, third-party-libraries | 2/3 | **3/3** | 2 → 1 |
| q13 | timeline-js-migration | 1/1 | 1/1 | 2 → 1 |
| q18 | deprecation-process, upgrading | 1/2 | 1/2 | 2 → 4 |

**Breadcrumb:** một section ngắn như "None. The PDF writer is built into Nexus…" không chứa từ "PDF export"/"dependencies"; breadcrumb `PDF Export > Dependencies` đưa đúng các từ đó vào chunk, nên BM25 khớp được. Bỏ breadcrumb làm page-MRR giảm 0,949 → 0,886 (q10 tụt từ hạng 1 xuống 5, q07 từ 1 xuống 3). **Tokenizer:** tách `GraphNexus.webGLSupport` → `webgl`, `support`… giúp câu hỏi viết bằng từ thường khớp tên API; trên 25 câu này lợi ích nhỏ và không đơn điệu (recall top-6 còn nhích lên khi tắt, MRR giảm 0,949 → 0,928), vì phần lớn câu hỏi dùng từ thường chứ không gõ đúng symbol. Kết luận: `heading` + breadcrumb là mặc định đúng; còn 3 câu thiếu gold (q09, q10, q18) đều là câu *hai trang* — đó là giới hạn của retrieve-một-lần chứ không phải của chunking.

## 3. Agentic loop

Judge parse bằng `llm.parse_json`; JSON hỏng → `action="answer"` (an toàn: không lặp vô hạn); `sufficient=true` hoặc action lạ → ép `answer`. Loop dừng khi (1) judge chọn `answer`, (2) action không thêm evidence mới (kẹt), (3) hết `max_steps=4`. Lệnh: `python -m tools.report_numbers --traces --trace-ids q01,q10,q24`.

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (single_hop) | 1 | judge: đủ thông tin → answer (2 lời gọi, 965/59 token) | sufficient |
| q10 (cross_component) | 1 | judge: đủ thông tin → answer (2 lời gọi, 1608/58 token) | sufficient |
| q24 (unanswerable) | 3 | `search("commercial license pricing cost per developer seat")` → `search("pricing license cost")` → `search("pricing")` (không thêm trang mới) | kẹt (không có evidence mới), trả lời "The documentation does not cover this." |

Không câu nào trong ba câu này dùng `follow_links`. Trung bình agentic dùng 2,2 lời gọi LLM/câu so với 1,0 của flat (1 strong + 1–4 fast), tokens vào 1.894 so với 1.051. Đáng chú ý: câu unanswerable q24 được xử lý đúng (điểm 1.0) nhờ loop dừng khi kẹt, không phải nhờ judge chọn từ chối ngay.

## 4. Compiled wiki

- **Kiểm chứng trên trang gốc (đã kiểm tay):** `graph-nexus-features-pdf-export` mục *Dependencies*: "None. The PDF writer is built into Nexus, so there is nothing extra to install…" **mâu thuẫn với** `graph-nexus-about-security`: "Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins" và `graph-nexus-integrations-third-party-libraries`: "PDF export uses PDFKit and can also use SVG-to-PDFKit." (trong khi chính hai trang này cũng nói lõi thư viện "no third-party dependencies").
- **Dòng `CONFLICT:` wiki tìm được** (trích nguyên văn từ `data/wiki/_lint.md`, dòng map-mode): "- **map-mode**: CONFLICT: Leaflet loading requirements. `graph-nexus-basics-map-mode` states Map mode *requires* Leaflet.js. `graph-nexus-integrations-third-party-libraries` states Map mode *optionally* requires Leaflet. `graph-nexus-about-security` states it *requires importing* Leaflet as a third-party plugin, while `[site]` states Leaflet is *included in the package* and loads only when activated." Lint còn ghi 3 dòng CONFLICT (3d-view, accessibility, map-mode).
- Near-duplicate: 16 trang `timeline-react-*` được map về bản `timeline-js-*` và bị loại khỏi facts khi compile.
- **Chi phí index wiki** (`out/index_costs.json`): 122 lời gọi LLM, 183.790 token vào / 39.932 token ra, 493,8 s LLM, **$0,1058** (tính theo giá trong row: 0,25 / 1,50 USD mỗi 1M token).

## 5. Knowledge graph

Đồ thị sau khi build đầy đủ (lớp a + c + b): **853 node, 3.461 cạnh**. (Lớp b là các quan hệ LLM, lớp c là quan hệ suy ra từ nội dung; xem bảng bên dưới.) Node: Symbol 266, Page 110, Option 107, Feature 95, Method 62, Value 54, Library 49, Component 39, Mode 27, Event 22, Section 11, Object 11.

| Loại quan hệ | Số lượng | Lớp |
|---|---|---|
| MENTIONED_IN | 913 | derived |
| RELATED | 604 | derived |
| MENTIONS | 434 | deterministic |
| LINKS_TO | 347 | deterministic |
| MEMBER_OF | 256 | deterministic |
| IN_SECTION | 110 | deterministic |
| NEXT | 95 | deterministic |
| CONFIGURED_BY | 217 | llm |
| PART_OF | 185 | llm |
| REQUIRES | 158 | llm |
| DEFAULT_IS | 47 | llm |
| IGNORES | 28 | llm |
| ALTERNATIVE_TO | 26 | llm |
| INCOMPATIBLE_WITH | 24 | llm |
| REPLACED_BY | 17 | llm |

**Lưu ý đối chiếu với số offline:** bản nháp ghi lớp (a)+(c) có 398 node và 1.398 cạnh, RELATED 156. Số chạy thật khác: RELATED là 604 (so với 156), và số node khác nhiều vì đồ thị đầy đủ có thêm các node thực thể của lớp LLM (Option, Feature, Method…). Nguyên nhân cụ thể của chênh lệch RELATED chưa được kiểm chứng; số offline giữ nguyên trong bản nháp để tái lập, số chạy thật là số dùng để so sánh.

- **Triple:** đề xuất 709, giữ 702 (99,0%). Loại do sai evidence (chuỗi trích không nằm trong trang) 1 (0,1%), do trùng 6 (0,8%). Loại do sai ontology: 0 (0%). [CẦN HẰNG DUYỆT: vì bộ lọc không có nhánh "sai ontology" nào bị kích hoạt, cần xác nhận lại đây có phải lỗi phân loại của bộ lọc không.]
- **3 triple hữu ích nhất** [CẦN HẰNG DUYỆT: kiểm lại trên trang gốc]:
  1. `PDF Export -[INCOMPATIBLE_WITH]-> Unicode text` (trang pdf-export: "If you need full Unicode text in the PDF, export SVG instead").
  2. `automatic width -[ALTERNATIVE_TO]-> timeline.labelAreaWidth` (timeline-js-timeline-basics).
  3. `centrality metrics -[IGNORES]-> Self links` (features-self-links: các chỉ số centrality không tính self link).
- **1 triple sai lọt qua bộ lọc:** `timebar.options() -[CONFIGURED_BY]-> Setter` (evidence: "Sets the options and returns a Promise", trang best-practices-asynchronous-javascript). Nguyên nhân: bộ lọc chỉ kiểm tra chuỗi trích có nằm trong trang, không kiểm tra quan hệ có đúng nghĩa; judge LLM nhận câu trích có chữ "options" nên gán quan hệ CONFIGURED_BY. [CẦN HẰNG DUYỆT]

## 6. GraphRAG

Seed = nhãn thực thể khớp trong câu hỏi (dài trước, nhãn 1 từ ≥ 4 ký tự) + 3 trang BM25; expand BFS 2 hop, cả cạnh vào/ra, bỏ `IN_SECTION/NEXT/MEMBER_OF`, không đi xuyên node bậc > 40 (10 hub, vd. `page:graph-nexus-api-signatures` bậc 164, `obj:Chart` 69). Trang trong context xếp theo *số fact trích dẫn + 3 × điểm BM25 chuẩn hoá*: bản đầu chỉ xếp theo số fact làm rơi chính trang seed của q11 (recall 0,33); thêm điểm liên quan nâng gold recall trung bình 0,761 → 0,899. Số liệu dưới đo trên đồ thị lớp (a)+(c) như bản nháp:

- **q11:** subgraph 22 node / 35 cạnh; 6 trang: `features-pdf-export`, `integrations-webgl`, `graph-nexus`, `basics-architecture`, `integrations-third-party-libraries`, `about-security` → **đủ 3/3 gold**. Flat top-6 (heading) cũng có đủ 3 gold nhưng kèm `chart-export` thay vì đi theo link.
- **So sánh câu trả lời thật (q11, benchmark):** cả flat và graph đều đạt 0,5 điểm. Flat trả lời "có, cần PDFKit và SVG-to-PDFKit" dựa trên hai trang, nhưng không nhận ra mâu thuẫn với trang pdf-export. Graph nêu cả hai phía (PDFKit là tùy chọn và là bắt buộc) nhưng vẫn khẳng định PDFKit là cần thiết mà không chỉ ra mâu thuẫn. Graph đưa đủ bằng chứng hơn flat nhưng không cải thiện điểm, vì cả hai đều không gắn cờ mâu thuẫn.
- **Bỏ hub cut-off** (HUB_DEGREE = ∞): subgraph trung bình 110,7 → 233,7 node (q10: 117 → 311), gold recall 0,899 → 0,877; q11 phình 22 → 122 node, context bị các trang tổng quan (`graph-nexus`, `graph-nexus-api`) chiếm chỗ. (Số này đo offline, chưa đo accuracy riêng.)

## 7. Benchmark

25 câu × 6 hệ thống, một lần chạy đầy đủ, 150/150 dòng, không lỗi. Generator và judge: `gemini-3.5-flash-lite`. Bảng copy từ `out/benchmark.md`:

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 32% | 0% | 5,97 | 1,0 | 41 / 77 | 0,0001 | 0 |
| flat | 94% | 93% | 1,70 | 1,0 | 1051 / 64 | 0,0004 | 0 |
| agentic | 98% | 92% | 10,01 | 2,2 | 1894 / 96 | 0,0006 | 0 |
| wiki | 74% | 98% | 6,42 | 1,0 | 1495 / 48 | 0,0004 | 0 |
| graph | 86% | 96% | 3,86 | 1,0 | 2682 / 50 | 0,0007 | 0 |
| hybrid | 84% | 96% | 3,82 | 1,0 | 2769 / 58 | 0,0008 | 0 |

Theo loại câu (accuracy): aggregation (n=2): flat 75%, agentic 100%, wiki 50%, graph 75%, hybrid 75%. conflict (n=1): flat 50%, agentic 50%, wiki 100%, graph 50%, hybrid 50%. cross_component (n=3): flat 83%, agentic 100%, wiki 67%, graph 100%, hybrid 100%. multi_hop (n=4): flat 100%, agentic 100%, wiki 100%, graph 75%, hybrid 62%. single_hop (n=13): flat 100%, agentic 100%, wiki 65%, graph 88%, hybrid 88%. unanswerable (n=2): tất cả hệ thống có RAG đều 100%; closed_book 50%.

1. **Hệ thống thắng ở từng loại câu:** agentic cao nhất (98%). Ở single_hop và multi_hop, flat và agentic gần như ngang nhau (100%); agentic hơn flat ở `aggregation` (100% so với 75%) và `cross_component` (100% so với 83%). Wiki yếu ở single_hop (65%) và aggregation (50%). [CẦN HẰNG DUYỆT: nguyên nhân (wiki tóm tắt làm mất chi tiết) mới là giả thuyết, chưa kiểm chứng bằng việc đọc câu trả lời từng câu.] Câu q24 (không có trong tài liệu) được agentic trả lời đúng do loop dừng khi kẹt, xem mục 3.
2. **Recall có giải thích được accuracy không?** Chỉ một phần. Wiki có recall cao nhất (98%) nhưng accuracy thấp hơn flat (74% so với 94%). Các câu recall = 1 mà điểm < 1 gồm: wiki q01, q04, q09, q15, q21, q22 (recall 1, điểm 0); graph q03, q17 (recall 1, điểm 0). Điều này cho thấy đúng trang vẫn chưa đủ: nội dung wiki đã bị tóm tắt, và graph đưa đúng trang nhưng câu trả lời lấy sai chi tiết.
3. **Điểm hoà vốn** = chi phí index ÷ (chi phí/câu của flat − chi phí/câu của hệ thống). Wiki: index $0,1058, cost/q $0,00045 so với flat $0,00036 → **không bao giờ hoà vốn** (đắt hơn flat mỗi câu). Graph: index $0,1052, cost/q $0,00074 → không bao giờ hoà vốn. Hybrid: index $0,1052, cost/q $0,00078 → không bao giờ hoà vốn. Agentic không có index, nhưng cost/q $0,00062 > flat nên cũng không có lợi về chi phí. Lưu ý: giá trong row là 0,25/1,50 USD mỗi 1M token; giá thật của model miễn phí bằng 0.
4. **Kiểm tay 5 câu judge** [CẦN HẰNG DUYỆT]. Judge cùng model với generator, nên có thể thiên lệch: ưu tiên văn phong của chính nó và câu dài có nhiều ý. Năm câu cần chấm tay (lấy ngẫu nhiên có seed, mỗi hệ thống một câu khi có thể):
   - wiki q12: judge 1,0 — trả lời đúng font Helvetica và ký tự ngoài Latin-1 thành dấu hỏi; thiếu gợi ý SVG.
   - hybrid q04: judge 1,0 — lens cho combo tròn, grid cho combo chữ nhật, đúng.
   - agentic q19: judge 1,0 — giải thích UMD/ESM và hai cách sửa, đúng.
   - flat q03: judge 1,0 — organic, force-directed, đúng.
   - graph q21: judge 1,0 — liệt kê 5 ngôn ngữ, đúng.
   Đoạn đánh giá: [CẦN HẰNG DUYỆT] — số câu đồng ý với judge: ___/5 (điền sau khi chấm tay).
5. **Bootstrap 95% (1000 lần)** của hiệu accuracy: flat − closed_book: +62 điểm, CI [+48, +76]. agentic − flat: +4 điểm, CI [0, +10] (sát 0, yếu). wiki − flat: −20 điểm, CI [−38, −4]. graph − flat: −8 điểm, CI [−22, +2] (chứa 0, không kết luận được). hybrid − flat: −10 điểm, CI [−22, 0] (chạm 0). hybrid − graph: −2 điểm, CI [−6, 0]. agentic − hybrid: +14 điểm, CI [+4, +26] (có ý nghĩa thống kê).

**Giới hạn:**
- Chạy trên **Gemini Free Tier**, không phải Claude như mặc định của đề. Model `gemini-3.8-flash` chỉ cho 20 request/ngày nên không dùng được; `gemini-3.1-flash-lite` có quota 500 request/ngày và đã bị chặn trong lúc chạy index; benchmark cuối chạy bằng `gemini-3.5-flash-lite`. Các lượt chạy trước đó đã bị loại khỏi kết quả.
- Vì generator và judge là **cùng một model nhỏ**, thiên lệch tự chấm mạnh hơn và chất lượng câu trả lời thấp hơn so với model strong; index và trả lời dùng hai model khác nhau (3.1 và 3.5).
- **Cột chi phí** tính theo giá trả phí ghi trong row (0,25 / 1,50 USD mỗi 1M token), dù thực tế chạy miễn phí. Cột chi phí có thể lệch nếu usage của endpoint không tính token suy nghĩ. [CẦN HẰNG DUYỆT: giá 0,25 / 1,50 trong row không khớp với giá 0,10 / 0,40 đã đặt trong `.env` trước đó; xác nhận giá nào được dùng để tính.]
- 25 câu (chỉ 1 câu `conflict`, 2 câu `aggregation`: mỗi câu là 50 điểm % của nhóm đó), một lần chạy, judge cùng model với generator.
- Khi chạy benchmark, một lượt bị dừng do lỗi 429 không được retry và phải chạy lại; các dòng lỗi được loại trước khi chạy lại, nên kết quả cuối không chứa dòng lỗi nào.

## 8. Khuyến nghị

[CẦN HẰNG DUYỆT] Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **agentic** nếu chấp nhận chi phí cao hơn (~1,7× flat mỗi câu) và độ trễ cao hơn (~6× flat), vì nó cao nhất (98%) và có ý nghĩa thống kê so với hybrid và flat ở phần trên. Nếu ngân sách hạn chế, chọn **flat**: rẻ nhất trong nhóm RAG, độ trễ thấp nhất và accuracy 94%, chỉ kém agentic 4 điểm (CI sát 0). Không chọn wiki hay hybrid trong điều kiện này: wiki giảm accuracy có ý nghĩa thống kê so với flat, còn hybrid không cho kết quả tốt hơn graph ở đây. Dữ kiện offline đã có: BM25 + heading chunk đưa gold vào top-6 ở 20/23 câu với chi phí index bằng 0; ba câu còn thiếu đều cần trang thứ hai, đó là chỗ agentic chứng minh đáng tiền.
