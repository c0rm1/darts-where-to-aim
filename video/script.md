# Day 10 · Why bad darts players shouldn't aim at treble 20

## Short (~50 s)

| # | Time | Camera | On screen | Line |
| --- | --- | --- | --- | --- |
| 1 | 0-4s | HEAD (at a dartboard if you can) | – | The World Championship starts this week. Everyone at the pub aims at treble 20. Most of them shouldn't. |
| 2 | 4-12s | SCREEN | where_to_aim.png, left panel | Treat a throw as a cloud around where you aimed. Blur the board by that cloud and you get the expected score of every spot. |
| 3 | 12-20s | SCREEN | left panel zoom, star on T20 | A pro's cloud is tiny. Treble 20 wins. |
| 4 | 20-30s | SCREEN | middle panel, star jumps to 19 | Average under about 60? The best spot moves to the 19. Miss there and you land in 7s and 16s, not 1s and 5s. |
| 5 | 30-38s | SCREEN | right panel, star near the 16 | Beginner? Aim left of the bull. Six more points a visit than aiming at the top. |
| 6 | 38-45s | SCREEN | bayes_sigma.png curves narrowing | And I can tell which group you're in from fifteen darts' scores. |
| 7 | 45-50s | HEAD | – | So: what's your average? Code's in my bio. |

## Walkthrough (~3 min)
1. **The board as a function (0:00-0:25).** Geometry in millimetres, scores from (x, y).
2. **The throw model (0:25-1:00).** Circular Gaussian; expected score = convolution; one FFT per skill level.
3. **Three players (1:00-1:40).** The heatmaps; σ to 3-dart average.
4. **The path of the best aim (1:40-2:10).** T20 → T19 → 7/16 → left of the bull; what it costs to ignore it.
5. **Bayes from scores (2:10-2:45).** Posterior after 6, 15 and 60 darts; the exam corner's σ MLE.
6. **Limits (2:45-3:00).** Real throws are elliptical; rhythm and checkouts.
