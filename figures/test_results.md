| ID | Test | Input | Expected | Actual | Result |
|---|---|---|---|---|---|
| TC01 | Unicode key cleaning | ['1F602', 'FE0F'] | 1f602 | 1f602 | PASS |
| TC02 | Emoji character to key | '😂' | 1f602 | 1f602 | PASS |
| TC03 | Skin-tone variant detected | '1f44d-1f3fd' (👍🏽) | True | True | PASS |
| TC04 | Arrow must not be mirrored | 'left arrow' | False | False | PASS |
| TC05 | Cat may be mirrored | 'cat face' | True | True | PASS |
| TC06 | Prompt tidy-up + style tag | '  ghost  ', 'noto 3d' | ghost, noto 3d style | ghost, noto 3d style | PASS |
| TC07 | No style chosen | 'cat', 'any' | cat | cat | PASS |
| TC08 | Valid settings accepted | steps 40, guidance 5, seed 0, n 4 | 0 problem(s) | 0 problem(s) | PASS |
| TC09 | Too few steps rejected | steps 0 | 1 problem(s) | 1 problem(s) | PASS |
| TC10 | Several bad values rejected | guidance 25, seed -1 | 2 problem(s) | 2 problem(s) | PASS |
| TC11 | Text typed instead of number | steps 'forty' | 1 problem(s) | 1 problem(s) | PASS |
| TC12 | Captions vary but stay on topic | 😂, 200 captions | no invented words | 43 different captions, 0 with invented words | PASS |
| TC13 | Noise formula end points | t = 0 and t = 1 | both True | t=0 gives clean: True, t=1 gives noise: True | PASS |
| TC14 | Sampler: same seed, reaches target | perfect model, seed 7 | identical, distance ≈ 0 | identical: True, distance to target: 0e+00 | PASS |
| TC15 | Learning-rate schedule | step 0, 1000, 100000 | rise to 2e-4, end at 2e-5 | 2.0e-07 -> 2.0e-04 -> 2.0e-05 | PASS |
