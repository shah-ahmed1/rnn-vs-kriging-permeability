<p align="center">
    <img src="https://github.com/GeostatsGuy/GeostatsPy/blob/master/TCG_color_logo.png?raw=true" width="220" height="240" />
</p>

<h1 align="center">Can a Recurrent Neural Network Learn Spatial Continuity?</h1>
<h3 align="center">RNN vs. kriging and co-kriging for estimating a permeability log from a porosity log and core plugs</h3>

#### Shahrukh Ahmed
#### Hildebrand Department of Petroleum and Geosystems Engineering, Cockrell School of Engineering

### CS Capstone Project (PGE 379), The University of Texas at Austin

Workflow supervision and review by:

#### Supervisor: Prof. Michael Pyrcz, Ph.D., P.Eng., Professor, The University of Texas at Austin
[Twitter](https://twitter.com/geostatsguy) | [GitHub](https://github.com/GeostatsGuy) | [Website](http://michaelpyrcz.com) | [GoogleScholar](https://scholar.google.com/citations?user=QVZ20eQAAAAJ&hl=en&oi=ao) | [Geostatistics Book](https://www.amazon.com/Geostatistical-Reservoir-Modeling-Michael-Pyrcz/dp/0199731446) | [YouTube](https://www.youtube.com/channel/UCLqEr-xV-ceHdXXXrTId5ig)  | [Applied Geostats in Python e-book](https://geostatsguy.github.io/GeostatsPyDemos_Book/intro.html) | [Applied Machine Learning in Python e-book](https://geostatsguy.github.io/MachineLearningDemos_Book/) | [LinkedIn](https://www.linkedin.com/in/michael-pyrcz-61a648a1)

***

### Executive Summary

Recurrent neural networks carry information forward through the weight on their recurrent connection, but it is not clear whether that memory can stand in for the spatial continuity a variogram gives kriging, or how much of it a network actually uses. I built an RNN from scratch in NumPy and compared it with ordinary, collocated and full co-kriging for estimating a 400 m permeability log from a porosity log and 21 core plugs, on 40 synthetic wells where the truth is known, scoring accuracy, uncertainty and memory. Trained on logs simulated from the fitted variogram, with no leakage, the RNN beats collocated co-kriging in 31 of 40 wells but falls short of full co-kriging, and its memory recovers about 95% of what kriging gets from the plugs while fading about twice as fast; trained on the one well alone, it learns no useful memory. I recommend teaching an RNN with the variogram (simulating training logs from it) rather than training on a single well, benchmarking against full co-kriging rather than only collocated co-kriging, and taking its uncertainty from simulation.

### Key Results

| | Normalized RMSE between plugs | First 20 m past the data |
|---|---|---|
| Full co-kriging | **0.30** | **0.61** |
| **RNN (trained on simulated logs)** | **0.35** | **0.66** |
| Collocated co-kriging | 0.37 | 0.67 |
| Ordinary kriging | 0.42 | 0.89 |
| RNN trained on the one well | 0.64 | 0.91 |

*Normalized RMSE: 0 is perfect, 1 is no better than guessing the mean. 40 test wells.*

### Methods

| Name | What it is |
|---|---|
| OK | Ordinary kriging of the plugs |
| CoK | Collocated co-kriging with the porosity log (Markov model 1) |
| CoK full | Full co-kriging: porosity regression plus kriging of its residual. Also uses the porosity at the plug depths |
| RNN-A | RNN trained on the one well's 21 plugs |
| RNN-C | RNN trained on logs simulated from the variogram fitted to the plugs, 21 values kept from each |
| KE | The RNN's error at the plugs, kriged and added back, so it honors the data exactly |

The RNN reads the log one metre at a time, in both directions:

$$h_t = \tanh(W_{xh}\,x_t + \gamma\,W_{hh}\,h_{t-1} + b_h)$$

A plug's value is an input only at its own depth. After that, only the recurrent weight $W_{hh}$ can carry it forward. Setting $\gamma = 0$ cuts the memory, which is how its value is measured.

## Figures

### 1. Variogram audit
![Variogram audit](figures/fig1_variogram_audit.png)
**What you're looking at:** (a) the average variogram of 300 simulated truth logs against the model; (b) a two-structure model whose contributions add to 0.8 instead of the 1.0 sill; (c) kriging with each model.

**What to look for:** in (a), the black and red curves overlapping and levelling off at 1.0; in (c), the spikes at every plug when the model falls short of the sill.

### 2. The well
![The well](figures/fig2_the_well.png)
**What you're looking at:** well 0: its porosity log, its permeability truth with the 21 plugs, and the variogram fitted from those plugs. Grey bands are the 100 m zones with no plugs.

**What to look for:** how far the range fitted from only 21 points lands from the true 40 m. Every method has to work with that fitted model, not the truth.

### 3. Truth model, data and training
![Truth model, data and training](figures/fig2_truth_data_training.png)
**What you're looking at:** the four pieces kept separate: the truth model (the variogram), a truth log (used only for scoring), the data (porosity log and 21 plugs), and what RNN-C trains on (simulated logs, with the 21 purple values kept from each).

**What to look for:** the RNN never sees the grey simulated lines or the truth log, only 21 values per log, the same amount of data a real well gives.

### 4. Correcting the RNN at the data
![Equal footing](figures/fig3_equal_footing.png)
**What you're looking at:** (a) the RNN's miss at each plug before correction (black bars), (b) the corrected logs, (c) the variogram ranges used to krige the error, for 40 wells.

**What to look for:** the misses in (a) going to zero in (b) with no kinks, and the error's own variogram range coming out shorter than the permeability range.

### 5. Before and after, with the truth
![Before and after](figures/fig4_before_after_logs.png)
**What you're looking at:** well 0 along depth for five methods: the estimate (color), the truth (black), the P10–P90 band (shaded) and the plugs (red). The boxes give normalized RMSE, goodness and inlier ratio for each zone.

**What to look for:** estimates tracking the truth between the plugs and flattening out in the grey no-plug zones, and bands that widen away from the data.

### 6. Interpolation: error vs. distance from the nearest plug
![Interpolation error vs distance](figures/fig5_interp_distance.png)
**What you're looking at:** error against signed distance from the nearest plug (y-axis: 0 is the plug, negative above it, positive below), as bias, mean absolute error and normalized RMSE, for 40 wells.

**What to look for:** zero error at 0 for every corrected method, how fast each curve grows away from the plug, and which line stays furthest left (smallest error).

### 7. Interpolation with irregular plugs
![Irregular plugs](figures/fig5b_interp_irregular.png)
**What you're looking at:** the same plot for 20 wells with plugs at random depths, so the distances reach 15 m.

**What to look for:** whether the ordering from the regular-plug plot holds further from the data. Past about 10 m the curves get noisy, because few depths are that far from a plug.

### 8. Extrapolation: error vs. distance past the data
![Extrapolation error vs distance](figures/fig6_extrap_distance.png)
**What you're looking at:** error against distance past the data. 0 is the cored interval; negative goes up above the first plug, positive goes down below the last. The blue band is one fitted variogram range.

**What to look for:** the gap between methods in the first 10–20 m, where memory and kriging weights still help, and every curve settling to the regression or the mean beyond the range.

### 9. Uncertainty check
![Goodness and inlier ratio](figures/fig7_goodness_dispersion.png)
**What you're looking at:** goodness (top) and inlier ratio (bottom) for each method across 40 wells, by zone. Box = P25–P75, whiskers = P10–P90, dashed line = perfect.

**What to look for:** boxes sitting on the dashed line (uncertainty that is right) and how tall they are (how consistent that is from well to well).

### 10. Well-by-well comparison
![Paired comparison](figures/fig7b_paired.png)
**What you're looking at:** one dot per well: the RNN's normalized RMSE against co-kriging's (circles: collocated, squares: full).

**What to look for:** which side of the 1:1 line the dots fall on. Below the line, the RNN won that well; the legend counts the wins.

### 11. How much is memory used?
![Memory](figures/fig8_memory.png)
**What you're looking at:** (a) error variance removed by spatial information, kriging against RNN memory; (b) how the estimate below the last plug moves when that plug is raised by one standard deviation; (c) the share of the RNN's hidden-state input that comes from memory, depth by depth.

**What to look for:** how close the RNN bars come to kriging's in (a), how much faster the RNN curves decay than the kriging weight in (b), and the dips at every plug in (c).

## Running It

```bash
pip install -r requirements.txt
jupyter notebook rnn_vs_kriging_permeability_log.ipynb
```

With `rnn_cache.npz` in the folder, the notebook runs in about 2 minutes. Delete it to retrain all 380 networks from scratch (about 40 minutes on a laptop CPU). No GPU is needed.

| File | |
|---|---|
| `rnn_vs_kriging_permeability_log.ipynb` | The full workflow, executed, with findings after each section |
| `rnn_cache.npz` | Trained networks, so the notebook reruns in minutes |
| `results_summary.json` | Every number reported, machine-readable |
| `figures/` | All figures, regenerated by the notebook |

## References

- Almeida, A. S., & Journel, A. G. (1994). Joint simulation of multiple variables with a Markov-type coregionalization model. *Mathematical Geology*, 26, 565–588.
- Deutsch, C. V. (1997). Direct assessment of local accuracy and precision. In *Geostatistics Wollongong '96*, 115–125.
- Pyrcz, M. J. (2024). *Applied Machine Learning in Python: A Hands-on Guide with Code*. https://doi.org/10.5281/zenodo.15169139
- Pyrcz, M. J., & Deutsch, C. V. (2014). *Geostatistical Reservoir Modeling* (2nd ed.). Oxford University Press.
- Xu, W., Tran, T. T., Srivastava, R. M., & Journel, A. G. (1992). Integrating seismic data in reservoir modeling: the collocated cokriging alternative. SPE 24742.

## About

#### Course Materials

This workflow builds on Dr. Pyrcz's openly shared Subsurface Machine Learning course content:

* the [Applied Machine Learning in Python e-book](https://geostatsguy.github.io/MachineLearningDemos_Book/intro.html), whose [Recurrent Neural Networks chapter](https://geostatsguy.github.io/MachineLearningDemos_Book/MachineLearning_RNN.html) is the starting point for the RNN here
* the [course lectures on YouTube](https://www.youtube.com/playlist?list=PLG19vXLQHvSC2ZKFIkgVpI9fCjkN38kwf) and the [course repository on GitHub](https://github.com/GeostatsGuy/MachineLearningCourse)

#### About the Author

Shahrukh Ahmed is a petroleum engineering student at The University of Texas at Austin (graduate December 2026), interested in subsurface data analytics, geostatistics and machine learning.

[LinkedIn](https://www.linkedin.com/in/shahrukhsahmed/) | [GitHub](https://github.com/shah-ahmed1) | [Email](mailto:shahrukhsahmed0@gmail.com)

#### About the Supervising Professor

Michael Pyrcz is a professor in the [Cockrell School of Engineering](https://cockrell.utexas.edu/faculty-directory/alphabetical/p) and the [Jackson School of Geosciences](https://www.jsg.utexas.edu/researcher/michael_pyrcz/) at [The University of Texas at Austin](https://www.utexas.edu/), where he researches and teaches subsurface, spatial data analytics, geostatistics and machine learning. All of his university lectures are on his [YouTube Channel](https://www.youtube.com/@GeostatsGuyLectures), with interactive dashboards and well-documented workflows on his [GitHub account](https://github.com/GeostatsGuy).

## License

MIT. See [LICENSE](LICENSE).
