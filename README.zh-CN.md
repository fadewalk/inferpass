# inferpass

[English](README.md) | **简体中文** · [项目主页](https://fadewalk.github.io/inferpass/)

**LLM 推理的发布门禁。** 上线前就算出 goodput、容量余量和每百万 token 成本；变更之后，如果性能或成本退化，直接卡住发布。

名字来自 *inference + pass*：推理能不能放行，用数字说话。

大多数 LLM 基础设施工具只告诉你集群有多忙。inferpass 回答的是决定一次发布的那三个问题：

- **这套配置在我们的流量下能满足 SLO 吗？**（看 goodput，不看吞吐）
- **在这套硬件上，一百万输出 token 要多少钱？**
- **刚才这次变更，是不是把上面两件事弄差了？**

它是一个门禁，不是又一块大盘，也不是又一个压测工具。它读取 `vllm bench serve`、GuideLLM、AIPerf 已经产出的压测结果，转成带退出码的 Go / No-Go 判定，直接进 CI。

```
                    ┌──────────────┐
  plan.yaml  ──────▶│  inferpass   │──────▶ 容量 + 成本报告
                    │     plan     │
                    └──────────────┘
                    ┌──────────────┐
  baseline.json ───▶│  inferpass   │──────▶ PASS / WARN / FAIL（退出码 0/0/1）
  candidate.json ──▶│     gate     │
                    └──────────────┘
```

## 安装

```bash
# 直接从 v0.5.0 release 装，一个 wheel，不需要编译
pip install https://github.com/fadewalk/inferpass/releases/download/v0.5.0/inferpass-0.5.0-py3-none-any.whl

# 或者从源码装，如果你还想要测试和示例
pip install -e ".[dev]"
```

需要 Python 3.10+。运行时只依赖 PyYAML。不用编译任何东西，估算器、门禁和趋势分析都不需要 GPU。

## 一、买卡之前先算

```bash
inferpass plan -f examples/qwen3-32b-h100.yaml
```

```text
| 项目                        | 数值                                                |
| SLO 内最大并发              | 199（SLO：TTFT ≤ 800 ms，TPOT ≤ 50 ms）             |
| goodput                     | 13.81 req/s · 7,070 output tok/s                    |
| 成本                        | $0.12 / 1M 输出 token · $0.04 / 1M 总 token          |
| 瓶颈                        | kv_memory                                           |
```

只要名字在内置目录里，最少两个字段就够：

```yaml
model:    { name: Qwen3-32B, dtype: fp8 }
hardware: { name: H100-SXM-80GB, count: 1, tp: 1 }
```

SLO、输入输出长度、效率因子、单价都有显式默认值，可以逐项覆盖。`inferpass sweep -f plan.yaml` 会扫 bf16/fp8 × TP 1/2/4/8，按每百万 token 成本排序。

估算器是 roofline 模型：prefill 受算力约束（FP8 走 FP8 算力通道，不是套 BF16），decode 受带宽约束，KV cache 决定能装多少并发。它刻意偏保守，**采购前必须用实测校准**。设计思路见 [docs/DESIGN.md](docs/DESIGN.md)，每个公式和常数的出处见 [docs/REFERENCES.md](docs/REFERENCES.md)，字段说明见 [docs/CONFIGURATION.md](docs/CONFIGURATION.md)。

生产里的 prompt 大多是共享前缀。加一个 `prefix_cache` 块，估算就不再对命中的 token 收 prefill 的账——但前提是工作集装得进 KV 池：越过那条线，命中率是断崖（AWS 实测 99.4% → 24.9% → 0%），`plan` 会退回按冷 prefill 估算并在报告里写明 `prefix cache cliff`。同一张 H100、8,192 token 的 prompt，85% 命中率会把计划从 8 并发 / 0.83 req/s 变成 79 并发 / 3.06 req/s。示例见 `examples/qwen3-32b-h100-prefix-cache.yaml` 和 `examples/reports/plan-prefix-cache.md`。

## 二、给发布装一道门

```bash
vllm bench serve --model Qwen/Qwen3-32B --save-result --result-filename cand.json

inferpass baseline save --name qwen3-32b-h100 --file cand.json
inferpass gate --baseline-name qwen3-32b-h100 --candidate next.json
```

```text
# inferpass gate — FAIL

| 指标                     | 基线     | 候选     | 变化    | 阈值 | 95% 置信区间   | 判定 |
| TTFT p95 (ms)            | 402.00   | 540.00   | +34.3%  | 10%  | [+18.0, +55.6] | FAIL |
| TPOT p95 (ms)            | 31.80    | 36.50    | +14.8%  | 10%  | [-15.6, +29.3] | WARN |
| 输出吞吐 (tok/s)         | 8,207.00 | 7,180.00 | -12.5%  | 5%   | -              | FAIL |
```

PASS/WARN 退出 `0`，FAIL 退出 `1`，可以直接接流水线：

```yaml
- name: inference release gate
  run: |
    inferpass gate \
      --baseline-name qwen3-32b-h100 \
      --candidate artifacts/candidate.json \
      --latency-threshold 10 \
      --throughput-threshold 5
```

压测结果里带原始逐请求样本时，差值会附一个 bootstrap 95% 置信区间。区间跨零的“退化”降级为 WARN，不会因为噪声把发布拦下来。

### 它读什么，以及它拒绝假设什么

三家工具对同一个数有不同的写法。vLLM 给 `mean_ttft_ms` 加一个百分位列表，AIPerf 在每个指标块里声明 `unit`，GuideLLM 一边用 `*_ms` 字段、一边把 `request_latency` 写成**秒**。靠字段名子串去匹配的解析器能把三份都读出来，但至少会读错一份。

所以先认布局，再按文件自己声明的单位换算成毫秒。单位立不住的值直接丢弃并留痕，绝不默认它是毫秒——800 ms 和 0.8 s 能通过同一个阈值，含义完全不同。

百分位只从文件报告的数组里取。文件没报的百分位，只在相邻两点之间插值并标注；源数据只到 p90，报告里就没有 p95。inter-token latency 永远不拿来顶替 TPOT，两者量的是不同区间。

`examples/bench-vllm-real.json`、`bench-aiperf.json`、`bench-guidellm.json` 各放一份真实布局样例。门禁会在报告里打印两侧识别到的布局；两侧用的不是同一个工具时，判定封顶在 WARN——差值来自换了量具，不构成“改动变好了”的证据。

如果文件里还带 SLO 约束下的 goodput（`vllm bench serve --goodput`），它会单独占一行参与判定。吞吐没掉而 goodput 掉了，正是尾部悄悄滑出 SLO 的特征。

一对真实 vLLM 数据只因为 goodput 被拦下（吞吐和 TPOT 都没动，TTFT 只是 WARN），见 `examples/reports/gate.md`。

### 跑起来的，是不是你以为的那份配置？

门禁比较的是两份 benchmark 文件，而这两份文件描述的都是“当时真正在跑的东西”。有些开关会悄悄回退——在不支持的版本上要 FP8 KV cache、选项改名、benchmark 打到旧副本上——然后一个干净的 PASS 回答的是另一个问题。

用 `--readback` 传一份从候选 benchmark 所打的那台服务上抓回来的小 JSON：

```json
{
  "declared": {"model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", "kv_cache_dtype": "fp8", "prefix_caching": true},
  "observed": {"model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", "kv_cache_dtype": "auto"}
}
```

`declared` 里的每个字段都必须被 `observed` 确认。值不一致、或者服务没报这个字段，会把判定压到 WARN 并点名是哪个字段——`examples/readback-mismatch.json` 就是那个 `fp8` → `auto` 的回退，报告里写 `kv_cache_dtype: declared 'fp8' / observed 'auto'`。它不会把 PASS 变成 FAIL：声明说错了不是回归，是验证判定的对象错了。报告里总会写明这次有没有 readback；渲染出来的 WARN 见 `examples/reports/gate-readback.md`。

### 这份 benchmark 长得像生产流量吗？

benchmark 说明的是改动在“它跑的那个负载”上表现如何。如果它跑的是 1,024 token 的 prompt，而生产的中位请求是 4,096 token，那么一个干净的 PASS 只是关于 benchmark 的结论，不是关于生产的结论。

`--traffic` 接收生产环境的 Prometheus `/metrics` 快照，用其中的 prompt / 生成长度直方图对比 benchmark 的平均长度（vLLM 的 `total_input` / `total_output` 除以 `completed`）：

```bash
inferpass gate --baseline-name qwen3-32b-h100 --candidate cand.json \
  --traffic prod-metrics.txt
```

示例快照是一个长 prompt、短回答的服务（p50：prompt 1,621 token，输出 372 token）。`examples/bench-vllm-real.json`（1,024 进 / 1,024 出）的 prompt 长度匹配，但输出是生产 p50 的 2.75 倍，于是判定被压到 WARN 并写明原因，渲染结果见 `examples/reports/gate-traffic.md`。任一维度偏离生产 p50 超过 2 倍、或两侧中有一侧测不到，都会把 PASS 压到 WARN，不会把 PASS 变成 FAIL。

## 三、抓住门禁看不见的缓慢漂移

门禁比的是两次运行。真正更难发现的失败是：连续五次发布，每次慢 3%。每一次都过闸，到第六次延迟预算已经少了 16%。

```bash
inferpass baseline save --name qwen3-h100 --file release-1.json
# 每次发布被接受之后
inferpass trend --name qwen3-h100 --fail-on-creep
```

```text
# inferpass trend — CREEP

| 指标              | 首次   | 最新   | 累计   | 连续步数 | 区间合计 | 判定   |
| TTFT p95 (ms)     | 402.00 | 466.00 | +15.9% | 5        | +15.9%   | CREEP  |
| TPOT p95 (ms)     | 31.80  | 33.80  | +6.3%  | 5        | +6.3%    | STABLE |
| $/1M 输出 token   | 0.12   | 0.14   | +15.9% | 5        | +15.9%   | CREEP  |
```

判定规则：连续 3 步以上同向恶化，且合计超过该指标的预算（延迟和成本 10%，吞吐 5%）。中间出现一次回升就中断计数，一次坏发布不会污染整段历史。

这是唯一一个依赖「历史」的功能——基线库存在的理由就在这。也是 [docs/LANDSCAPE.md](docs/LANDSCAPE.md) 里那些工具都不做的事：它们只看两次运行。

可直接查看生成好的示例：[examples/reports/trend.md](examples/reports/trend.md)；用 `./examples/trend-demo.sh` 可复现，不需要 GPU，也不需要网络。

## 四、上线后验证当初的承诺

`plan` 是预测。服务跑起来之后，一份快照就够核对它是否成立：

```bash
curl -s localhost:8000/metrics > snap.txt
inferpass observe --metrics snap.txt --expect examples/qwen3-32b-h100.yaml --uptime-seconds 3600
```

```text
# inferpass observe — WORSE

| 指标              | 预期   | 实测   | 偏差   | 判定  |
| TTFT p95 (ms)     | 362.74 | 419.51 | +15.7% | WORSE |
| TPOT p95 (ms)     | 27.44  | 28.12  | +2.5%  | MATCH |
| $/1M 输出 token   | 0.12   | 0.12   | +1.8%  | MATCH |

SLO 达成：TTFT ≤ 800 ms 99.58%，TPOT ≤ 50 ms 100.00%
```

这是唯一一个拿「当初承诺」和「实际表现」对比的检查。看板回答「现在怎么样」，它回答「当初算得对不对」——而后者决定的是：该去校准效率系数，还是该回滚。

两条规则保证不说谎：联合 SLO 达成率只给区间（两个一维直方图里没有相关性信息）；计数器归零时不给速率，也不跨重启做平均。

`--save --name <基线名>` 会把这次观测写进 `gate` 和 `trend` 读的同一个库，运行期数据和发布数据共用一段历史。

## 五、知道现在还剩多少余量

延迟 p95 告诉你已经晚了。这个提前告诉你：

```bash
inferpass headroom -f examples/qwen3-32b-h100.yaml --metrics snap.txt
```

```text
# inferpass headroom — TIGHT

| 维度       | 容量          | 现在      | 余量                |
| 并发请求   | 199（plan）   | 165       | +14.5%（23.9 个位子）|
| KV cache   | 95% 水位      | 83%       | +12.0 个百分点       |
| 排队       | 0             | 0         | -                   |
```

公式是 `running × (watermark − kv_usage) / kv_usage`：按当前平均形状，还能再塞多少个请求才到水位。只要两个 gauge，不要历史、不要数据库，所以它能做成探针或循环任务。

该说不知道的时候它绝不给数：服务空闲、缺 KV 指标、缺 plan 容量，一律 `unknown` 并说明原因，不会回 `ok`。空闲是危险的那种情况——0/0 看起来像无限容量。`--fail-on-tight` 可以把 TIGHT 变成调度器能用的退出码。

## 它不是什么

- **不是压测工具。** 压测请用 [vLLM bench](https://docs.vllm.ai/en/latest/benchmarking/cli/)、[GuideLLM](https://github.com/vllm-project/guidellm)、[AIPerf](https://github.com/ai-dynamo/aiperf)，它们造负载比这个工具强得多。
- **不是监控系统。** Prometheus、DCGM、Grafana 继续用。inferpass 消费它们的结论，不替代它们。
- **不是成本分摊。** [OpenCost](https://opencost.io/) 已经在按 namespace 拆 GPU 账单。inferpass 算的是**某套配置的单元经济性**——给定 SLO 下的 $/M token，这是另一个问题。
- **不是模拟器。** 估算值误差很大。真正可信的是 `gate`，因为它比的是两次实测。

## 在技术栈里的位置

| 层 | 工具 | 与 inferpass 的关系 |
|---|---|---|
| GPU 遥测 | DCGM Exporter | 不消费；容量假设硬件健康 |
| 引擎指标 | vLLM / SGLang `/metrics` | 同一套信号定义；`observe` 读快照核对 plan |
| 负载生成 | vLLM bench、GuideLLM、AIPerf | 读取它们的 JSON 输出 |
| 成本分摊 | OpenCost + llm-d | 互补：分摊 vs 单元成本 |
| 发布决策 | **inferpass** | 缺失的 Go / No-Go 层 |

## 路线图

- [x] `plan` — 从 YAML 算出容量、goodput、$/M token
- [x] `sweep` — 精度 × TP 对比
- [x] `gate` — 基线 vs 候选，带 bootstrap 置信区间
- [x] `baseline` — 本地 SQLite 基线库
- [x] `trend` — 跨基线的累积漂移检测
- [x] `observe` — 用 `/metrics` 快照核对当初的预测
- [x] `headroom` — 从 KV 占用算出剩余并发
- [x] vLLM / AIPerf / GuideLLM 各自的布局读取器，单位从文件读而不是假设
- [x] `gate --readback` — 声明的服务端配置 vs 实际观测；不一致把 PASS 压到 WARN
- [x] `plan` 的 `prefix_cache` — 缓存 prefill、工作集断崖判定
- [x] `gate --traffic` — 生产 prompt / 输出长度直方图对比 benchmark 形态
- [ ] `gate --plan` — 阈值从 plan 文件继承，不再靠命令行参数
- [ ] `headroom` exporter — 同一个数字做成 Prometheus gauge，供 HPA 使用
- [ ] GitHub Action + PR 评论

## 文档

| 文档 | 内容 |
|---|---|
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | 每个配置字段、默认值、校准步骤、退出码 |
| [docs/DESIGN.md](docs/DESIGN.md) | 公式、判定逻辑、已知误差源 |
| [docs/REFERENCES.md](docs/REFERENCES.md) | 每个公式和常数的出处，以及它在什么条件下失效 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 模块契约、数据流、不变量、扩展点 |
| [docs/LANDSCAPE.md](docs/LANDSCAPE.md) | 已经有人做了什么、真正剩下什么、什么时候该停 |
| [docs/PRODUCT.md](docs/PRODUCT.md) | 用户、产品阶梯、竞争位、护城河 |
| [CHANGELOG.md](CHANGELOG.md) | 版本历史 |

## 参与贡献

项目刻意做小。最有价值的贡献是**校准报告**：真实硬件上测到的 TTFT / TPOT / 吞吐，配上 `plan` 的预测值，这样估算器的默认效率系数才不再是猜的。流程见 [CONTRIBUTING.md](CONTRIBUTING.md)，安全问题走 [SECURITY.md](SECURITY.md)。

## 许可证

MIT。
