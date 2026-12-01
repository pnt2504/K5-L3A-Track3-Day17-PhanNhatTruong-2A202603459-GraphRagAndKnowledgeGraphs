# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên** Phan Nhat Truong · **MSSV** 2A202603459

**Mô hình** OpenAI · strong `cx/gpt-6-sol` · fast `cx/gpt-6-luna`

## 0. Đọc repo

Sáu hệ thống trả lời cùng 25 câu, dùng cùng model strong để sinh câu trả lời và cùng rubric để chấm. `run_one()` tách token của hệ thống khỏi token của judge. `llm.imap()` gộp bộ đếm từng worker vào bộ đếm của luồng gọi. [Benchmark](kb/benchmark.py) · [Bộ đếm](kb/llm.py)

Trang WebGL có `prev`/`next` cho điều hướng, `links` cho liên kết chéo và `symbols` cho tên API. Graph tạo cạnh `NEXT`, `LINKS_TO` và `MENTIONS` từ metadata, còn agent dùng `links` và `next` khi gọi `follow_links`. Bộ câu hỏi có 13 single-hop, 4 multi-hop, 3 cross-component, 2 aggregation, 1 conflict và 2 unanswerable. Giả thuyết kiểm tra là flat dễ chọn một vế khi nguồn mâu thuẫn. [Trang WebGL](data/raw/graph-nexus-integrations-webgl.md) · [Bộ câu hỏi](data/questions.json)

## 1. Khám phá corpus

Corpus gồm 110 trang. Số trang theo section là about 5, basics 8, best-practices 7, examples 13, features 12, graph-nexus 3, installing 10, integrations 6, site 1, timeline-js 24, timeline-react 21. Tính theo ký tự Markdown sau metadata, dài nhất là `graph-nexus-timeline-js-api` (41.246), ngắn nhất là `examples-teammessages` (105). Build wiki tìm 16 cặp gần trùng. `Chart.load` xuất hiện trên 12 trang, `Chart.layout` trên 10 trang. [Corpus](data/raw) · [Số liệu build](out/index_costs.json)

Hai section Timeline có tổng cộng 45 trang, nên đoạn gần trùng có thể chiếm nhiều vị trí truy hồi. Với PDF export, các trang cùng khớp từ khóa lại đưa ra kết luận trái nhau. q11 cần ghép bằng chứng từ nhiều trang.

## 2. Chunking, BM25 và flat RAG

BM25 top 6 với 499 đoạn `fixed` và 809 đoạn `heading`. Các ô là số trang gold truy hồi được trên tổng số trang gold.

| Câu | Trang gold | Fixed | Heading |
|---|---|---:|---:|
| q01 | WebGL | 1/1 | 1/1 |
| q07 | Graph Centrality | 1/1 | 1/1 |
| q09 | Map Mode, Combos | 1/2 | 1/2 |
| q11 | PDF Export, Security, Third-party Libraries | 2/3 | 3/3 |
| q14 | Timeline React và JS Migration | 2/2 | 2/2 |
| q18 | Deprecation Process, Upgrading | 1/2 | 1/2 |

Recall trung bình trên 23 câu có gold là 92,0% với `fixed` và 93,5% với `heading`. Breadcrumb đưa tiêu đề và mục cha vào văn bản được chấm BM25. Tách camelCase cho phép khớp từng từ như `support` trong `GraphNexus.webGLSupport()`. RRF cộng điểm theo hạng khi bật embeddings. Lượt này chỉ dùng BM25. [Chunking](kb/chunking.py) · [Retriever](kb/retriever.py)

## 3. Agentic loop

| Câu | Trace | Lý do dừng |
|---|---|---|
| q01 | `answer` | Đủ bằng chứng ngay ở bước 1 |
| Câu kiểm tra riêng về các trang được WebGL liên kết | `follow_links(graph-nexus-integrations-webgl)` thêm 1 mục → `answer` | Đủ bằng chứng ở bước 2 |
| q25 | `search` thêm 4 mục → `search` thêm 0 mục | Lượt tìm thứ hai không thêm bằng chứng, câu trả lời từ chối |

q01 và q25 được phát lại từ cache benchmark. Câu về liên kết là lượt kiểm tra riêng bằng model thật vì 25 câu benchmark không dùng `follow_links`. So với flat, agentic tốn thêm trung bình **1,24 lời gọi, 1.044 token vào và 61 token ra** mỗi câu, tính cả controller fast và bỏ phần chấm. [Benchmark](out/benchmark.md)

## 4. Compiled wiki

> CONFLICT: PDF export’s writer is built in and requires no extra dependencies, imports or script tags [graph-nexus-features-pdf-export] vs PDF chart export requires importing PDFKit, with SVG-to-PDFKit optional [graph-nexus-about-security].

Đã đối chiếu mục Dependencies của PDF Export với ghi chú Security. Trang đầu nói PDF writer tích hợp sẵn. Security yêu cầu PDFKit, còn Platforms and Dependencies cũng liệt kê PDFKit cho PDF export. Đây là hai khẳng định đối lập trong corpus về cùng tính năng. Wiki có 22 chủ đề, dùng 132 lời gọi và 194.652 token vào / 46.792 token ra. [PDF Export](data/raw/graph-nexus-features-pdf-export.md#dependencies) · [Security](data/raw/graph-nexus-about-security.md) · [Platforms and Dependencies](data/raw/graph-nexus-integrations-third-party-libraries.md) · [Chi phí index](out/index_costs.json)

## 5. Knowledge graph

1.033 nút, gồm 266 Symbol, 242 Feature, 110 Page, 109 Option và 306 nút loại khác. Có 3.325 cạnh gồm 1.401 deterministic, 595 LLM và 1.329 derived. Các quan hệ nhiều nhất là `MENTIONED_IN` (919), `MENTIONS` (434), `MEMBER_OF` (415) và `RELATED` (410). Chi phí dựng graph là 110 lời gọi, 124.213 token vào / 65.653 token ra. [Chi phí và thống kê đầy đủ](out/index_costs.json)

Kiểm lại 110 phản hồi trích xuất đã lưu. Cả 595 triple đều được giữ, với 0/595 bị loại vì sai quan hệ ontology và 0/595 vì thiếu evidence theo bộ lọc hiện tại. Ba triple hữu ích là map mode `REQUIRES` Leaflet, 3D view `INCOMPATIBLE_WITH` map mode và PDF export `REQUIRES` PDFKit **theo trang Security**. Triple sai lọt qua là audio labels `REQUIRES` hover events. Trang Accessibility mô tả gắn âm thanh vào hover như một lựa chọn. Bộ lọc kiểm được câu trích có trong trang nhưng chưa kiểm được câu trích có hàm ý “bắt buộc” hay không. [Map Mode](data/raw/graph-nexus-basics-map-mode.md#nexus-and-leaflet) · [3D View](data/raw/graph-nexus-features-3d-view.md) · [Security](data/raw/graph-nexus-about-security.md) · [Accessibility](data/raw/graph-nexus-about-accessibility.md)

## 6. GraphRAG

Ở q11, subgraph chạm 48 trang. Ba trang gold đều được chạm, nhưng sáu passage cuối là Nexus, PDF Export, Chart Export, Timeline JS Export, Map Mode và Architecture. Gold recall giảm còn 1/3. Flat top 6 có 3/3 vì giữ cả Security và Third-party Libraries. Tắt ngưỡng hub 40 làm đồ thị con tăng từ 156 lên 270 nút và từ 314 lên 594 cạnh. 40 fact và 6 passage đầu ra vẫn giống hệt, nên ngữ cảnh sinh trả lời của phép thử này giữ nguyên. [Cài đặt GraphRAG](kb/graph_rag.py) · [Điểm q11](out/benchmark.md#per-question-scores)

## 7. Benchmark

| Hệ thống | Điểm TB | Recall | Giây | Lời gọi | Token vào / ra | USD/câu | Lỗi |
|---|---:|---:|---:|---:|---:|---:|---:|
| closed_book | 44% | 0% | 7,34 | 1,0 | 55 / 302 | 0,0031 | 0 |
| flat | 84% | 93% | 3,42 | 1,0 | 1008 / 63 | 0,0026 | 0 |
| agentic | 90% | 92% | 6,31 | 2,2 | 2052 / 125 | 0,0024 | 0 |
| wiki | 74% | 98% | 3,15 | 1,0 | 1202 / 67 | 0,0031 | 0 |
| graph | 74% | 80% | 3,14 | 1,0 | 2674 / 52 | 0,0059 | 0 |
| hybrid | 88% | 98% | 3,18 | 1,0 | 2842 / 63 | 0,0063 | 0 |

Agentic dẫn single-hop (92%), wiki dẫn conflict (100%) và flat dẫn cross-component (100%). Multi-hop đồng hạng giữa flat, agentic, wiki và hybrid (88%). Aggregation đồng hạng giữa agentic, graph và hybrid (100%). Unanswerable đồng hạng giữa agentic, wiki, graph và hybrid (100%). q11 minh họa giới hạn của recall. Flat và wiki đều có recall 1,0, nhưng wiki nêu mâu thuẫn nên được 1,0, còn flat chọn PDFKit nên được 0,5. Ở q21, wiki có recall 1,0 nhưng từ chối trả lời và được 0. [Kết quả đầy đủ](out/benchmark.md)

So với flat, chi phí/câu của wiki (~0,00307 USD) và graph (~0,00587 USD) đều cao hơn (~0,00265 USD của flat). Theo công thức `N = chi phí index / (chi phí flat mỗi câu − chi phí hệ thống mỗi câu)`, cả hai không có điểm hòa vốn dương theo giá cấu hình.

Đối chiếu câu trả lời đã lưu với tài liệu và rubric ở 5 câu. q01 flat **1** (đúng API), q11 flat **0,5** (bỏ vế mâu thuẫn), q14 graph **0** (từ chối dù trang React xác nhận thay đổi giống JS), q21 wiki **0** (bỏ danh sách ngôn ngữ), q25 agentic **1** (từ chối vì corpus không có hướng dẫn Svelte). Kết quả đối chiếu khớp judge **5/5** trên mẫu này. [WebGL](data/raw/graph-nexus-integrations-webgl.md) · [Timeline React Migration](data/raw/graph-nexus-timeline-react-migration.md) · [Rubric chấm](kb/benchmark.py)

Bootstrap cặp theo câu, lấy mẫu lại 25 câu có hoàn lại 1.000 lần, seed 17. Agentic hơn flat 6 điểm phần trăm, khoảng 95% từ **−4 đến +16** điểm, chứa 0. Giới hạn gồm 25 câu, một lượt benchmark, giá token mặc định và cùng model strong cho sinh và chấm. Judge có thể ưu tiên cách diễn đạt quen thuộc hoặc câu dài.

## 8. Khuyến nghị

Với tài liệu SDK tương tự, dùng flat làm mặc định vì đạt 84% với 3,42 giây mỗi câu. Thử dùng agentic khi cần tìm thêm bằng chứng hoặc kiểm tra câu có thể nằm ngoài corpus, rồi đo lại trên mẫu lớn hơn vì lượt này agentic mất 6,31 giây. Dùng wiki để rà mâu thuẫn định kỳ, như ở q11. Trước khi đưa graph vào luồng trả lời, kiểm tra độ phủ trang nguồn và rà các quan hệ suy diễn quá mức như ví dụ audio labels.
