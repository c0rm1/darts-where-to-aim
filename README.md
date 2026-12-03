# Where should you aim at the dartboard?

**What a coach would do with this:** every player's accuracy can be summarised by one number, the spread σ of their darts around the point they aimed at. Given σ, this model returns the aim point that maximises expected score. It also estimates σ from nothing but a list of scores, using Bayes, so a coach can tell a county player in 15 darts whether treble 20 is costing them points.

## Question

Treble 20 is the highest-scoring bed on the board, and it sits between the 1 and the 5. Below what skill level does aiming at it stop being the right choice, and where should everyone else aim?

## Method

- **The board:** regulation geometry in mm (bull 6.35, outer bull 15.9, trebles 99 to 107, doubles 162 to 170) and the clockwise number order, so any (x, y) has a score.
- **The throw model:** darts land at aim + N(0, σ²I), a circular Gaussian (Tibshirani, Price and Taylor, 2011). The expected score of every aim point is the score map convolved with that Gaussian, which is one FFT per σ.
- **Skill as an average:** for each σ, the 3-dart average you'd get aiming at T20 maps σ onto the number every darts fan knows.
- **Fitting the PDF:**
  - With dart positions (e.g. from a photo), the MLE is σ = √(mean squared miss / 2).
  - With only scores, Bayes gives P(σ | scores) ∝ P(scores | σ) P(σ). The likelihood of each score under σ is estimated by simulation with add-a-half smoothing, on a grid with a flat prior.
- **kNN:** "players with your average aim here" is a distance-weighted kNN on a KD-tree over the σ sweep, with k chosen by leave-one-out CV.

## Results (`python run.py`)

![Where to aim](figures/where_to_aim.png)

- **T20 stops being the best aim at σ ≈ 17 mm, a 3-dart average of about 59.** Below that the best spot jumps to the **T19 / outer 19** area. Then, as accuracy falls further, it drifts in through the 7 and 16 towards the left of the bull (`figures/aim_path.png`).
- **What aiming at T20 costs you, per visit:**

  | Your average | Cost per visit |
  | --- | ---: |
  | 90 | 0.06 points (nothing) |
  | 60 | 0.6 points |
  | 45 | 2.7 points |
  | 35 | 4.8 points |

  At 35, that's 14% of your score thrown away (`figures/gain.png`).
- **Pub league (σ = 25 mm):** aiming at outer 19 scores 47.5 per visit, against 44.8 aiming at T20. **Beginner (σ = 55 mm):** inner 16 scores 38.0, against 32.0.
- **Bayes on 60 simulated darts from a σ = 25 mm player:** the 90% credible interval narrows as the darts come in (`figures/bayes_sigma.png`):

  | Darts | 90% credible interval |
  | ---: | --- |
  | 6 | 6 to 24 mm (barely informative) |
  | 15 | 20 to 34 mm |
  | 60 | 20 to 26 mm |
- **kNN:** k = 3 was best on leave-one-out CV, with a mean error of 4.0 mm in the aim point (k = 1: 4.3 mm, k = 9: 6.7 mm).

## Limitations

- Real throws aren't circular. Most players miss more up and down than side to side. The model takes a full covariance easily (swap the kernel), but needs real dart positions to fit it.
- Players also aim at T20 to stay in rhythm and for the checkout set-up. This is pure points per visit, not match strategy.
- The Bayes example uses simulated darts. Point it at your own 60 darts to get your σ.

## Exam corner (COMP47490)

- **Bayes' theorem on a grid:** posterior ∝ likelihood × prior, normalised by the sum. With a flat prior the posterior's peak is the MLE.
- **Fitting a PDF:** for a circular Gaussian centred on a known aim, the log-likelihood is -n log(2πσ²) - Σd²/(2σ²). Setting its derivative to zero gives σ² = Σd² / 2n.
- **kNN:** weighted by 1/d, a KD-tree for the queries, and k by leave-one-out CV. Small k overfits the sweep's steps, and large k averages across the jump from T20 to T19.

## Run it

```
pip install -r requirements.txt
python run.py      # figures/ + results.json, ~10 s, no downloads
pytest
```
