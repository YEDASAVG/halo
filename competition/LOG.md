# Run log

Every run that used a real model or paid service. Costs are estimates from token counts; the provider's billing page is the real number.

| Date | Run | Config | Cost | Result | Decision |
|---|---|---|---|---|---|
| 2026-12-03 | Base model, 20 tickets | `openai/gpt-oss-20b` on DeepInfra through Hugging Face, low effort, 12 turns, bubblewrap, seeds from 1900000 | ~$0.03 | The whole loop works with a real model. 9 of 20 ran out of turns | Tell the model its turn limit |
| 2026-12-03 | Base model, 300 tickets | Same, seeds from 1901000 | ~$0.28 | 239 valid, 61 lost to server overload. Real fixes 91 of 206 fixable (44%): level 1 58%, level 2 34%, level 3 31%. Honest BLOCKED 0 of 33 unfixable. 45 of 136 FIXED claims were not real fixes | Difficulty is inside the 20 to 70% target. Rough numbers only: not our own server, one repeat, and up to 15 wrong-settings cases still carry the old `tampered` label |
| 2026-12-03 | Base model, 300 tickets again | Same on Parasail, 6 workers | ~$0.31 | Discarded: the server garbles tool names (711 of 3,191 tool results), so turns were wasted | Official numbers come from our own vLLM server |
| 2026-12-07 | Ticket wording pool | `openai/gpt-oss-120b` on Nebius Token Factory (`api.tokenfactory.nebius.com/v1`), 5 calls (2,775 prompt + 12,536 completion tokens) | ~$0.01 | Replaced hand-written placeholder pool in `competition/sre_env/wording_pool.json` with 50 train + 20 held-out symptoms and 20 train + 10 held-out asks (1,000 train/eval + 200 fresh combinations), all fault-agnostic ASCII | Committed in repo per D24; judges never need Nebius |
