# Hugging Face model-card snapshot manifest

Captured read-only from the live `closestfriend` Hugging Face repositories on
2026-08-21 with `hf download`. These files are the recovery baseline for the
public-card remediation work; corrected drafts live elsewhere.

| Repository | Revision | Snapshot | SHA-256 |
|---|---|---|---|
| `closestfriend/brie-v2-3b` | `8c79a1e5d2cdaf01a3dc1fbe81f4f92cedd13d98` | `brie-v2-3b.md` | `2f45fdb973352dc77d32a17e97ac0f14e5902340e8dc96834f6d756fa9e867a8` |
| `closestfriend/brie-v2-7b` | `37c2f6a5eff9acbece3da9c0d4a71b3b1aff4a0e` | `brie-v2-7b.md` | `6b4152949f266514a49e59a60eee6a082f3932d4cea02fe4bdbf5c6124dc16fa` |
| `closestfriend/brie-llama-3b` | `225f320f7218e565da0655ee0ed2c31ebd78ca18` | `brie-llama-3b.md` | `b44f1ef027056eabc82076bd43f239b35e70216279913d08da572ca2902be0a4` |
| `closestfriend/brie-qwen2.5-0.5b` | `acad7d767bece1486f2e6644820f784b3bcb6b5e` | `brie-qwen2.5-0.5b.md` | `af2310879f5b1e10905d300dfecb85cccdcdaa7170f259933eb6d7c8baf1a85a` |
| `closestfriend/brie-v2-qwen2.5-3b` | `a1531e140d91b70f19e783c71cd149a389681228` | `brie-v2-qwen2.5-3b.md` | `1f4cdd8a780377c4c08d35a484016b20a9618112c93fb66f7cfe267e43a70012` |
| `closestfriend/brie-v3-qwen3-0.6b` | `bf5e1c1cd52931ae855b9167d73c3416a420de20` | `brie-v3-qwen3-0.6b.md` | `7d39fec5a10d1aa91c65f4f2ca2fb74b9e52197209d1fb93e0d01a72f29ababd` |

The first five snapshots are byte-identical to their downloaded `README.md`
blobs. The final upstream blob has no terminal newline. The checked-in snapshot
adds only that newline because repository patches normalize text-file endings;
its upstream SHA-256 is
`61399b8d60bdc7d1d5370b05b20632418f75991b5f1ff321fe047af8fef95565`.
