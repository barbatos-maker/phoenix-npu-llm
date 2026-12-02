# phoenix-npu-llm

**AMD Ryzen AI "Phoenix" NPU (XDNA 1세대)** Windows 환경에서 **[IRON / mlir-aie](https://github.com/Xilinx/mlir-aie)** 로 직접 구현한 LLM 추론 엔진입니다.  
ONNX나 벤더 런타임 없이, 디코드 전 과정을 NPU의 AIE2 코어 16개에서 `bf16` / `int8` / `int4`(W4A16)로 실행합니다.

> **실험적 프로젝트입니다.** Ryzen 5 PRO 7640HS 미니 PC 1대(Windows 11, NPU 기본 전원 모드)에서 개발·측정했으며 AMD와 무관합니다.

[English README](README.md)

---

## 핵심 기능

- **디코드 전 과정 NPU 실행:** 정규화, RoPE, KV 캐시 어텐션, 게이트 MLP, 짧은 합성곱, LM 헤드까지 토큰당 NPU 1회 호출로 처리합니다.
- **4비트 양자화 (`--w4`, W4A16 g128):** `int8` 대비 가중치 메모리를 절반으로 줄이고 디코드 속도를 약 2배 높입니다. LM 헤드도 4비트로 돌리며 매 토큰 상위 64개 로짓만 호스트에서 원본 `bf16` 행으로 정밀 재계산합니다(`~1.5–2.2 ms`, `ΔKL +0.001–0.004`).
- **한영 오프라인 W4 보정 패커 (`src/pack_w4.py`):** 한영 코퍼스로 레이어별 스트리밍 AWQ-lite / 가드 GPTQ 보정을 수행해 디스크 캐시에 저장하며, 엔진이 자동 로드합니다(`gptq_v1 > awq_v1 > rtn_v1`).
- **0-RAM 추측 디코딩 (`--spec`):** 기존 2-시퀀스 커널을 단일 공유 KV 캐시로 재사용(`+30 MB` RAM)하고 n-gram 프롬프트 조회로 검증합니다. 반복·RAG·코드 편집에서 최대 **1.89×** 가속되며 일반 대화는 페널티가 없습니다.
- **OpenAI 호환 서버 (`src/gen_server.py`):** `/v1/chat/completions`, `/v1/completions`, SSE 스트리밍, 대화 캐시 재사용, 2-요청 배치, 디스크 팩 캐시(**웜 스타트 4–9초**, 콜드 24–40초).

---

## 주요 벤치마크 (Ryzen 5 PRO 7640HS, Windows 11)

### 디코드 속도 & 가중치 메모리 (`tmax=2048`, B=1)

| 모델 | 포맷 | 가중치 버퍼 | 피크 속도 | 비고 |
|---|---|---:|---:|---|
| `Llama-3.2-1B-Instruct` | `int8` (`--w8`) | 1,217 MiB | 14.8 tok/s (67.4 ms) | 동일 조건 기준선 |
| `Llama-3.2-1B-Instruct` | `int4` (`--w4`, W8 LM) | 739 MiB | 29.3 tok/s (34.1 ms) | `--tune w4_lm=0` |
| `Llama-3.2-1B-Instruct` | **`int4` (`--w4`, 기본값)** | **609 MiB (-50%)** | **33.1 tok/s (30.2 ms)** | `w4_lm=1, topk=64` |
| `Kanana-2-1.3B` | `int4` (`--w4`, W8 `w2`) | ~748 MiB | 14.3 tok/s (69.7 ms) | `--tune w4_w2=0` |
| `Kanana-2-1.3B` | **`int4` (`--w4`, 기본값)** | **~635 MiB** | **27.9 tok/s (35.8 ms)** | `w2` K-패딩 `5760→5888` (**1.95×**) |

*11개 계열 14개 모델 전체 벤치마크 및 `llama.cpp` 대비 에너지 측정: [docs/results.md](docs/results.md)*

### W4 보정 품질 (`Llama-3.2-1B-Instruct`, 한영 혼합 1,024 위치)

| 구성 | Top-1 일치율 | 평균 KL (전체) | 영어 KL | 한국어 KL |
|---|---:|---:|---:|---:|
| `int8` (`--w8`) | 97.56% | 0.00152 | — | — |
| `int4` `rtn_v1` (온라인 RTN, W8 LM) | 62.40% | 0.4100 | 0.340 | 0.516 |
| `int4` `awq_v1` (`--recipe awq`, ~68초) | 64.84% | 0.3098 (-24%) | 0.203 | 0.397 |
| `int4` `gptq_v1` (`--recipe gptq`, 풀 W4) | 71.58% | **0.2126 (-48%)** | 0.146 | 0.267 |
| `int4` `gptq_v1` + `--tune w4_w2=0` (`down_proj` W8) | **84.57%** | **0.0673 (-84%)** | 0.057 | **0.076 (6.8× 개선)** |

`Kanana-2-1.3B`에서도 `awq_v1`(~93초) 적용 시 영어 KL `1.084 → 0.691`(-36%), 한국어 KL `0.596 → 0.317`(-47%) 개선을 확인했습니다.

### 추측 디코딩 (`--spec`, `Llama-3.2-1B-Instruct` W4, greedy)

| 작업 유형 | 토큰 일치율 | 속도 향상 | 비고 |
|---|---:|---:|---|
| 반복 / 인용 | 100% | **1.80–1.89×** | 피크 최대 **46 tok/s** |
| RAG | 100% | **1.25–1.26×** | 프롬프트 n-gram 재사용 |
| 코드 편집 | 100% | **1.09–1.14×** | — |
| 일반 대화 | 100% | **0.98–1.02×** | 미스 시 `B=1` 자동 폴백 |

---

## 빠른 시작

전체 환경 설치(IRON / `mlir-aie`, XRT, Peano): [docs/setup.md](docs/setup.md)

```cmd
:: 1. 모델 내려받기
python src\model_download.py llama-3.2-1b-instruct

:: 2. (선택) 한영 오프라인 W4 보정 1회 실행 (NPU_PACK_CACHE에 자동 저장·로드)
python src\pack_w4.py --model llama-3.2-1b-instruct --recipe gptq

:: 3. OpenAI 호환 서버 실행 (W4 + 추측 디코딩)
python src\gen_server.py --model llama-3.2-1b-instruct --w4 --tmax 2048 --spec
```

CLI 옵션, 튜닝 노브, 서버 설정 상세: [docs/usage.md](docs/usage.md).

---

## 문서 및 구성

| 경로 | 설명 |
|---|---|
| [docs/setup.md](docs/setup.md) | Windows 환경 및 `mlir-aie` / XRT 설치 가이드 |
| [docs/usage.md](docs/usage.md) | CLI 플래그, `pack_w4.py`, `NPU_PACK_CACHE`, 서버 API 및 보안 |
| [docs/design.md](docs/design.md) | AIE2 커널 설계, W4A16, 프리필 GEMM, 공유 KV 검증, 차기 과제 |
| [docs/results.md](docs/results.md) | 14개 모델 전체 성능표, 정확도, `llama.cpp` 대비 에너지 |
| `src/gen_{spec,family,design,engine}.py`, `src/gen_kern.cc` | 핵심 NPU 디코드 엔진 및 모델 계열 정의 |
| `src/prefill_gemm.py`, `src/q4_dequant.cc`, `src/q8_dequant.cc` | 가중치 버퍼 공유 NPU 프리필 GEMM 커널 |
| `src/pack_w4.py`, `src/cal_bilingual.txt`, `src/spec_draft.py` | 오프라인 W4 보정 패커 및 프롬프트 조회 초안기 |
| `src/gen_server.py`, `src/gen_run.py`, `src/qual_*.py` | OpenAI HTTP 서버, 테스트 도구, KL 정확도 평가 |

---

## 한계

- **하드웨어:** Phoenix XDNA1 (`Ryzen 5 PRO 7640HS`, Windows 11)에서만 검증했습니다. 단순 생성 속도는 내장 GPU(`llama.cpp`)가 약 2.5배 빠르며, NPU의 강점은 저전력과 GPU·CPU L3 캐시 무간섭입니다.
- **지원 구조:** `RMSNorm` + `RoPE` + `SwiGLU` 기반 Decoder-only 모델(`hidden_size <= 4096`, W4 기준 플랜상 최대 ~8B / 실사용 권장 1B–4B). `LayerNorm`, `GELU`, `MoE`, Encoder-Decoder 모델은 미지원입니다.
- **양자화:** `LFM3`(짧은 합성곱 + 출력 게이트)은 `bf16` 전용, `LFM2.5`는 W4 컴파일만 확인했습니다. 4비트는 정확도 손실이 있으므로 실사용 시 `pack_w4.py` 보정을 권장합니다.
- **추측 디코딩 (`--spec`):** 단일 슬롯·어텐션 전용 모델의 탐욕(`temperature=0`) 요청에만 적용됩니다(샘플링 요청은 일반 1토큰 디코드 자동 사용).

---

## 라이선스

Apache-2.0 WITH LLVM-exception ([LICENSE](LICENSE)) — 제3자 고지는 [NOTICE.md](NOTICE.md) 참고.  
코드와 문서는 저장소 소유자가 Claude(Anthropic) 및 Gemini / Antigravity(Google DeepMind)와 함께 작성했습니다.
