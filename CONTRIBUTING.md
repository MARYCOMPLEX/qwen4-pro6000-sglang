# Contributing to `qwen4-pro6000-sglang`

Thank you for your interest in improving Qwen4 + SGLang serving on Blackwell GPUs!

## Ways to Contribute
1. **Benchmarks on additional GPUs**: H100, H200, B200, RTX 5090, RTX PRO 6000 Max-Q, multi-GPU TP=2/4 configs.
2. **SGLang upstream PRs**: Help upstream incremental string streaming in `qwen4_detector.py` directly to [`sgl-project/sglang`](https://github.com/sgl-project/sglang).
3. **Translations**: Improvements to `docs/i18n/README.*.md` or adding new languages.
4. **Pitfall reports**: New CUDA / FlashInfer / Driver / Agent client incompatibilities with exact logs and fixes.

## Development & Pull Request Checklist
1. Never commit real API keys, Cloudflare Tunnel tokens, personal domains, or IP addresses.
2. Run offline tests before opening a PR:
   ```bash
   python -m unittest discover -s tests -v
   bash -n scripts/deploy_qwen4_pro6000.sh
   ```
3. Keep all contributions compatible with **Apache-2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
