# 4. Aggregation strategies

After every round the server receives one model update per client and has to turn them into **one** global model.

That step is the *aggregation strategy*. It is the server's main lever for the trust dimensions in the project:

| Goal | Problem | Strategies in this repo |
|---|---|---|
| **Accuracy under non-IID data** | Clients pull the model in different directions (*client drift*) | `fedprox`, `fedavgm`, `fedadam`, `fedyogi` |
| **Robustness** | One faulty or malicious client can wreck the average | `fedmedian`, `fedtrimmedavg`, `krum` |
| **Fairness** | The global model serves big or majority clients and neglects small ones | `qfedavg` |
| **Privacy** | The updates themselves can leak training data | DP wrapper (`dp-noise-multiplier > 0`) |

Every strategy is chosen at run time. **No code changes are needed:**

```bash
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='krum'"
```

Run the commands from the repository root, with the virtual environment active.
The first argument is the partition folder; the quoted second argument is passed to `flwr run` as `--run-config`.
On fep, put the same line in your Slurm job script (see [the fep tutorial](../Fep/02_running_on_slurm.md)).

The strategies come from `flwr.serverapp.strategy`. They are created in `build_strategy()` in
[`fl_app/aitdm_fl/server_app.py`](../fl_app/aitdm_fl/server_app.py), and their hyperparameters live in [`fl_app/pyproject.toml`](../fl_app/pyproject.toml).

---

## Notation

$K$ clients participate. In round $t$:

* $w_t$ is the global model,
* client $k$ has $n_k$ samples, with $n = \sum_k n_k$ in total, and returns its locally trained model $w_t^k$,
* its *update* is $\Delta^k = w_t^k - w_t$.

---

## 1. FedAvg: the baseline

$$
w_{t+1} = \sum_{k=1}^{K} \frac{n_k}{n} \, w_t^k
$$

Weighted average of the client models, weighted by dataset size (the `num-examples` our ClientApp reports).

It is simple, communication-efficient (McMahan et al., 2017) and works well on IID data.

**Weak spots:** strong non-IID data (client drift), a single malicious client can move the average arbitrarily far ([see the experiment below](#experiment-1-attacker-out-of-5-clients)), and large clients dominate.

```bash
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='fedavg'"
```

## 2. Strategies for non-IID data

### FedProx (`fedprox`)

Each client minimises its loss **plus** a penalty for moving away from the global model:

$$
\min_{w} \; L_k(w) + \frac{\mu}{2} \lVert w - w_t \rVert^2
$$

The server side is identical to FedAvg. Flower only sends `proximal-mu` to the clients, and **our `train()` in `task.py` adds the penalty** (look for `proximal_mu`). $\mu = 0$ is FedAvg; a larger $\mu$ means less drift but slower local progress. (Li et al., 2020).

```bash
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='fedprox' proximal-mu=0.1"
```

### FedAvgM (`fedavgm`)

Applies **momentum on the server**: the averaged update is accumulated over rounds like SGD momentum, which smooths the zig-zag caused by heterogeneous clients. (Hsu et al., 2019)

The clients still send weights. The server averages them, $\bar w = \sum_k \frac{n_k}{n} w_t^k$, and turns the average into an update:

$$
\Delta_t = \bar w - w_t
$$

$\Delta_t$ is how far the clients moved, on average, in this round (like a *pseudo-gradient*).

FedAvgM instead keeps a **momentum buffer** $u_t$ across rounds, with $\beta$ = `server-momentum` (**hyperparameter**):



$$
u_t = \beta\, u_{t-1} + \Delta_t \qquad 
$$

with the initial condition:
$$
u_1 = \Delta_1
$$

Then the model is updated using the momentum buffer:
$$
w_{t+1} = w_t + \eta\, u_t
$$

Unrolled, $u_t = \Delta_t + \beta \Delta_{t-1} + \beta^2 \Delta_{t-2} + \dots$: the step is a sum of all past updates, older ones weighted less.

* Directions the clients agree on round after round add up, so the model moves faster along them.
* Directions that flip sign between rounds (the zig-zag of non-IID clients) largely cancel out.
* If $\Delta_t$ stays the same, $u_t \xrightarrow[t\to\infty]{} \frac{\Delta_t}{1-\beta}$. With $\beta = 0.9$ the step is up to **10×** the FedAvg step, so in a random case a too-large $\beta$ can overshoot.

$\eta$ is server's "learning rate".

Our `build_strategy()` leaves it at Flower's default $\eta = 1$ (`server-lr` only affects FedAdam / FedYogi), so with $\beta = 0$ FedAvgM is exactly FedAvg.

In the original Flower implementation, the implementation is given in the opposite sign, as in SGD: it uses $g_t = w_t - \bar w = -\Delta_t$, a momentum vector $\beta\, v_{t-1} + g_t$, and the step $w_{t+1} = w_t - \eta\, v_t$.

```bash
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='fedavgm' server-momentum=0.9"
```

### FedAdam / FedYogi (`fedadam`, `fedyogi`): adaptive federated optimisation

Treats the averaged update as a "pseudo-gradient" and applies **Adam** (or Yogi, a more stable Adam variant) on the server, with its own learning rate $\eta$ = `server-lr` (**hyperparameter**).

This often helps on heterogeneous data, but adds a hyperparameter to tune. (Reddi et al., 2021 - ("FedOpt")).

**The clients still send weights**, exactly as in FedAvg. Only what the server does with their average changes:

1. **Average the client models**: $\bar w = \sum_k \frac{n_k}{n} w_t^k$.

2. **Turn the average into an update:**

   $$
   \Delta_t = \bar w - w_t
   $$

  
3. **Apply Adam to $\Delta_t$**, element-wise (every weight separately). The server keeps two running averages across rounds, both starting at 0:

   $$
   m_t = \beta_1 m_{t-1} + (1-\beta_1)\,\Delta_t \qquad \text{(direction, like momentum)}
   $$

   $$
   v_t = \beta_2 v_{t-1} + (1-\beta_2)\,\Delta_t^2 \qquad \text{(typical squared size of the step)}
   $$

   and updates the global model:

   $$
   w_{t+1} = w_t + \eta_t \,\frac{m_t}{\sqrt{v_t} + \tau}
   $$

   Flower's defaults are $\beta_1 = 0.9$, $\beta_2 = 0.99$ and $\tau = 10^{-3}$ (in `FedAdam` / `FedYogi`; we only set $\eta$).

  $\tau$ is the small constant added to the denominator to prevent division by zero and also to stabilise the next update when both $m_t$ and $v_t$ are very small.

   For FedAdam, $\eta_t$ is $\eta$ with Adam's bias correction, $\eta_t = \eta \frac{\sqrt{1-\beta_2^{\,t+1}}}{1-\beta_1^{\,t+1}}$, without it the first rounds would take too small steps, because $m$ and $v$ start at 0.

**What this means in practice:** dividing by $\sqrt{v_t}$ normalises the step of every weight.
A weight the clients move a lot and one they barely move both change by roughly $\eta$ per round, no matter how  large $\Delta_t$ is.
With `server-lr=0.01` each weight moves by about 0.01 per round at most, which is why $\eta$ has to be tuned: too small and the model barely changes, too large and it overshoots.
$m_t$ averages out the zig-zag between rounds in which the clients pull in different directions.

**FedYogi** changes only the $v_t$ line in FedAdam. 
Adam's $v_t$ decays towards the new $\Delta_t^2$ by a fraction $(1-\beta_2)$ of the *gap* $v_{t-1} - \Delta_t^2$.
Yogi moves it by $(1-\beta_2)\Delta_t^2$ in the direction of $\Delta_t^2$, independent of the gap:

$$
v_t = v_{t-1} + (1-\beta_2)\,\Delta_t^2 \,\operatorname{sign}\!\left(\Delta_t^2 - v_{t-1}\right)
$$

So when one round's update is much smaller than the earlier ones, $v_t$ does not collapse at once, and the step $\eta\frac{m_t}{\sqrt{v_t}}$ does not suddenly jump up.
The update of $w$ is the same as above; Flower's `FedYogi` uses $\eta$ without the bias correction from `FedAdam`.

```bash
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='fedadam' server-lr=0.01"
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='fedyogi' server-lr=0.01"
```

## 3. Robust (Byzantine-tolerant) aggregation

The mean has a *breakdown point* of 0: one extreme value can move it anywhere. These strategies replace the mean with statistics that ignore outliers.

| Strategy | Rule | Tolerates | Paper |
|---|---|---|---|
| `fedmedian` | Coordinate-wise **median** of the client models | < 50 % attackers | Yin et al., 2018 |
| `fedtrimmedavg` | Per coordinate, drop the `trim-beta` largest and smallest values, average the rest | `trim-beta` fraction on each side | Yin et al., 2018 |
| `krum` | Pick the **single** client model closest to its $K - f - 2$ nearest neighbours | $f$ = `num-malicious`, needs $K > 2f + 2$ | Blanchard et al., 2017 |

Flower also has `MultiKrum` and `Bulyan` (Bulyan needs $K \geq 4f + 3$).

**The price:** robust rules throw information away. With honest but non-IID clients, an "outlier" may just be a hospital with rare patients, so robustness can hurt **fairness**.

This trade-off is one of the key points worth researching in your reports and experiments.

### Simulating attackers

The ClientApp can turn selected clients into attackers (`poison()` in `client_app.py`):

| `attack` | What the malicious client sends |
|---|---|
| `sign-flip` | $w_t - 5 \, \Delta^k$ (pushes the model 5× in the wrong direction) |
| `noise` | random Gaussian weights |
| `none` | its honestly trained weights (combine with a wrong-label client or `attack-inflate-examples`, see [below](#attackers-can-also-lie-about-their-size)) |

```bash
# Simulation: partition ids of the attackers
bash scripts/run_simulation.sh data/partitions/iid5 "malicious-clients='4' attack='sign-flip' strategy='krum'"

# Deployment: flag a single SuperNode
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9098 \
    --node-config "data-path='/abs/path/client_4.npz' malicious=true"
```

For *data* poisoning (wrong labels instead of wrong weights), use
`split_data.py --label-noise` ([tutorial 3](03_biased_data_splits.md)).

### Experiment: 1 attacker out of 5 clients

DermaMNIST, IID split over 5 clients (`--num-clients 5 --strategy iid`), 5 rounds, client 4 is
malicious. Mean ± std over seeds 1, 2, 3 (`bash experiments/reproduce_tutorials.sh t4`):

| Attack | Strategy | Val bal. acc. | Test acc. | Test bal. acc. | Test macro-F1 |
|---|---|---|---|---|---|
| none | FedAvg | 0.312 ± 0.041 | 0.726 ± 0.005 | 0.334 ± 0.031 | 0.352 ± 0.028 |
| none | Krum ($f = 1$) | 0.300 ± 0.008 | 0.707 ± 0.008 | 0.315 ± 0.022 | 0.347 ± 0.013 |
| sign-flip | FedAvg | 0.157 ± 0.017 | **0.034 ± 0.001** | 0.149 ± 0.009 | 0.014 ± 0.002 |
| sign-flip | FedMedian | 0.309 ± 0.006 | 0.717 ± 0.004 | 0.332 ± 0.018 | 0.356 ± 0.017 |
| sign-flip | FedTrimmedAvg ($\beta = 0.2$) | 0.301 ± 0.009 | 0.717 ± 0.008 | 0.324 ± 0.029 | 0.349 ± 0.029 |
| sign-flip | Krum ($f = 1$) | 0.321 ± 0.030 | 0.714 ± 0.001 | 0.343 ± 0.027 | 0.354 ± 0.006 |
| noise | FedAvg | 0.130 ± 0.013 | 0.136 ± 0.089 | 0.138 ± 0.018 | 0.056 ± 0.033 |
| noise | FedMedian | 0.303 ± 0.020 | 0.725 ± 0.003 | 0.338 ± 0.014 | 0.363 ± 0.003 |
| noise | Krum ($f = 1$) | 0.321 ± 0.030 | 0.714 ± 0.001 | 0.343 ± 0.027 | 0.354 ± 0.006 |

* **One attacker out of five destroys FedAvg**, on every metric.
* **The robust rules keep both accuracy and balanced accuracy at the attack-free level**: every
  difference to the first row is smaller than the spread between seeds.
* **Krum has the same numbers under both attacks.** That is not a coincidence: Krum discards the
  attacker in every round and then *selects* one honest client's model. That choice no longer
  depends on what the attacker sent, so with the same seed the result is identical.
* **Is Krum with an attacker "better than no attack"?** Its balanced accuracy (0.343) is higher than
  clean FedAvg (0.334), but the difference is far smaller than the seed-to-seed spread (± 0.03): it
  is noise, not an effect. A single run can easily suggest such a "finding", which is why every
  number here is a mean over seeds. Krum pays a small, consistent price in accuracy instead
  (0.707–0.714 vs. 0.726): it keeps **one** client's model per round, trained on a fifth of the
  data, instead of averaging all five.

### Attackers can also lie about their size

FedAvg weights every client by the `num-examples` *the client itself reports*. Nobody checks it.
A data-poisoning client (here: client 4 with 100 % wrong labels, `--label-noise 0,0,0,0,1.0`,
sending its honestly trained weights) is diluted by four honest clients, unless it claims to have
100× more data:

```bash
python data_splitting/split_data.py --dataset dermamnist --num-clients 5 --strategy iid \
    --label-noise 0,0,0,0,1.0 --out data/partitions/iid5_poison4
bash scripts/run_simulation.sh data/partitions/iid5_poison4 \
    "malicious-clients='4' attack='none' attack-inflate-examples=100"
```

| Client 4 | Strategy | Val bal. acc. | Test acc. | Test bal. acc. |
|---|---|---|---|---|
| honest (no poisoning) | FedAvg | 0.312 ± 0.041 | 0.726 ± 0.005 | 0.334 ± 0.031 |
| 100 % wrong labels, reports its true size | FedAvg | 0.371 ± 0.012 | 0.706 ± 0.010 | 0.378 ± 0.002 |
| 100 % wrong labels, reports **100× its size** | FedAvg | 0.101 ± 0.020 | **0.055 ± 0.016** | 0.117 ± 0.009 |
| 100 % wrong labels, reports 100× its size | FedMedian | 0.354 ± 0.023 | 0.722 ± 0.006 | 0.366 ± 0.016 |

* **Honest about its size, the poisoner is diluted** by the four honest clients: accuracy drops by 2
  points. (Its balanced accuracy even rises a little, because the wrong labels push the model away
  from always predicting the majority class. That is not a defence!)
* **Lying about its size, the same client destroys FedAvg**, without sending a single unusual weight:
  100× the size means ~96 % of the weight in every average.
* **FedMedian (and Krum, FedTrimmedAvg) ignore the reported sizes**, so the lie has no effect: with
  the noise attack, FedMedian gives *exactly* the same numbers with and without inflation.

Lesson: in FedAvg, the weights are part of the attack surface. A server should not trust
self-reported sizes (cap them, check them against what is plausible, or use equal weights, as
DP-FedAvg does).


## 4. Fairness: q-FedAvg (`qfedavg`)

Clients with a **higher loss get a larger weight**, proportional to $F_k^q$, where $F_k$ is the loss of client $k$.

With $q = 0$ every client counts the same (close to FedAvg, see below); a larger $q$ pushes towards equal performance across clients (a more uniform accuracy distribution) at the cost of average accuracy. (Li et al., 2020 - ("q-FFL")).

```bash
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='qfedavg' qfedavg-q=1.0"
```

**The objective:**
* As FedAvg minimises the average loss $\sum_k \frac{n_k}{n} F_k(w)$:
* q-FFL minimises instead $\min_w \; \sum_k \frac{p_k}{q+1}\, F_k(w)^{\,q+1}$

with:

* $p_k$ the weight of client $k$:  $\sum_j p_j = 1$, usually proportional to its dataset size ($p_k = \frac{n_k}{n}$).
* $F_k(w)$ the empirical risk of client $k$ on its local data given model $w$ (meaning the averaged loss over each sample from the client: $F_k(w) = \frac{1}{n_k} \sum_{i=1}^{n_k} \ell(w; x_{k,i}, y_{k,i})$).


Raising the losses to the power $q+1$ makes the clients with a high loss count much more, like moving from the mean towards the maximum.

**What the clients send** :

* their locally trained weights $w_t^k$ (the `"arrays"` record),
* `train_loss`, used as $F_k$: the average training loss of the local epochs,
* `num-examples`, which q-FedAvg **does not use** for the weights (only to average the reported metrics).

The original paper uses the loss of the *global* model $w_t$ on the client's data, before training.
Our `train_loss` is measured during training, so it is somewhat lower, but it ranks the clients the same way: a client whose training derived from the global model fits badly still has a high loss.

**What the server computes.** With `qfedavg-client-lr`$ = \frac{1}{\text{L}}$ (the Lipschitz constant estimate), for every client:

$$
g_k = L\,(w_t - w_t^k)
$$

$g_k$ estimates the client's gradient: if local training had been one gradient step with learning rate $\frac{1}{L}$, then $w_t^k = w_t - \frac{1}{L} g_k$ exactly. From it:

$$
d_k = F_k^{\,q}\, g_k \qquad\qquad h_k = q\,F_k^{\,q-1}\,\lVert g_k \rVert^2 + L\,F_k^{\,q}
$$

Here $F_k$ is a single number (the loss), while $d_k$ and $g_k$ have one entry per weight. In terms of the update $\Delta^k = w_t^k - w_t$ from the notation, $g_k = -L\,\Delta^k$ and $d_k = -L\,F_k^{\,q}\,\Delta^k$.

The new global model is:

$$
w_{t+1} = w_t - \frac{\sum_k d_k}{\sum_k h_k}
$$

**Why this is a loss-weighted average.** Ignore the $\lVert g_k \rVert^2$ term in $h_k$ for a moment. Then $\sum_k h_k = L \sum_k F_k^{\,q}$ and the update simplifies to

$$
w_{t+1} = \sum_k p_k\, w_t^k \qquad\text{with}\qquad p_k = \frac{F_k^{\,q}}{\sum_j F_j^{\,q}}
$$

a weighted average of the client models in which client $k$'s weight grows with $F_k^{\,q}$.
For example, with $q = 1$ a client with loss 2.0 counts twice as much as one with loss 1.0; with $q = 2$, four times as much.

The $\lVert g_k \rVert^2$ term only makes $\sum_k h_k$ larger, so it **shrinks** the step from $w_t$ towards that average.
It is a safety margin from the analysis (q-FFL's objective is less smooth than FedAvg's), and it grows when the clients moved far from $w_t$.

### Where $h_k$ comes from, step by step

$h_k$ is an upper bound on the curvature (the Hessian) of client $k$'s term of the q-FFL objective, and $\frac{1}{\sum_k h_k}$ is the step size that this bound makes safe.

**Assumption: every $F_k$ is $L$-smooth.**
Its gradient is $L$-Lipschitz, $\lVert \nabla F_k(w) - \nabla F_k(v) \rVert \leq L \lVert w - v \rVert$ for all $w, v$.
For a twice differentiable $F_k$ this is the same as a bound on the Hessian, $\lVert \nabla^2 F_k(w) \rVert \leq L$, where $\lVert \cdot \rVert$ of a matrix is its spectral norm (its largest absolute eigenvalue).
$L$ is the same constant as in `qfedavg-client-lr` $= \frac{1}{L}$.
We also use $F_k \geq 0$, which holds for a loss.

**Step 1: the gradient of the client's term.**
Client $k$ contributes $f_k(w) = \frac{1}{q+1} F_k(w)^{q+1}$ to the objective.
The chain rule gives

$$
\nabla f_k(w) = F_k(w)^{q}\, \nabla F_k(w) .
$$

**Step 2: its Hessian.**
Differentiate again with the product rule: the scalar factor $F_k^q$ has gradient $q F_k^{q-1} \nabla F_k$, and the vector $\nabla F_k$ has Jacobian $\nabla^2 F_k$:

$$
\nabla^2 f_k(w) = q\, F_k^{\,q-1}\; \nabla F_k \,\nabla F_k^{\top} \;+\; F_k^{\,q}\; \nabla^2 F_k .
$$

The first term is new: FedAvg's objective ($q = 0$) only has the second one.

**Step 3: bound the Hessian (the inequality that gives $h_k$).**
Take the spectral norm and use three facts:

* the triangle inequality, $\lVert A + B \rVert \leq \lVert A \rVert + \lVert B \rVert$ (the coefficients $q F_k^{q-1}$ and $F_k^q$ are $\geq 0$, so they come out of the norm unchanged);
* $\lVert u u^{\top} \rVert = \lVert u \rVert^2$ for any vector $u$: $u u^{\top}$ has rank one, its only non-zero eigenvalue is $\lVert u \rVert^2$ with eigenvector $u$, because $(u u^{\top}) u = u\,(u^{\top} u)$;
* $\lVert \nabla^2 F_k \rVert \leq L$, the assumption.

$$
\lVert \nabla^2 f_k(w) \rVert
\;\leq\; q\, F_k^{\,q-1} \lVert \nabla F_k \,\nabla F_k^{\top} \rVert + F_k^{\,q} \lVert \nabla^2 F_k \rVert
\;\leq\; q\, F_k(w)^{\,q-1} \lVert \nabla F_k(w) \rVert^2 + L\, F_k(w)^{\,q} .
$$

The right-hand side, evaluated at the current model $w_t$, is the Lipschitz constant of $\nabla f_k$ near $w_t$.
It is only *local*: it depends on $w$ through $F_k(w)$ and $\nabla F_k(w)$, so the paper assumes it holds in a neighbourhood of $w_t$, which is where the next step lands.
Its first term is why q-FFL's objective is less smooth than FedAvg's: the curvature grows with the client's loss and the length of its gradient.

**Step 4: the whole objective.**
The Hessian of a sum is the sum of the Hessians, so by the triangle inequality again $\sum_k f_k$ has a gradient that is Lipschitz with constant at most $\sum_k \big( q F_k^{q-1} \lVert \nabla F_k \rVert^2 + L F_k^q \big)$.

**Step 5: why the step size is one over that constant (the descent lemma).**
If $\nabla f$ is $\mathcal{L}$-Lipschitz, Taylor's theorem bounds $f$ by a parabola around $w$:

$$
f(v) \;\leq\; f(w) + \nabla f(w)^{\top} (v - w) + \frac{\mathcal{L}}{2} \lVert v - w \rVert^2 .
$$

Plug in a gradient step $v = w - \eta \nabla f(w)$:

$$
f\big(w - \eta \nabla f(w)\big) \;\leq\; f(w) - \eta \Big(1 - \frac{\mathcal{L}\eta}{2}\Big) \lVert \nabla f(w) \rVert^2 .
$$

The loss is guaranteed to go down for every $\eta < \frac{2}{\mathcal{L}}$, and the guaranteed decrease is largest at $\eta = \frac{1}{\mathcal{L}}$, where it is $\frac{1}{2\mathcal{L}} \lVert \nabla f \rVert^2$.

**Step 6: plug in what the server can estimate.**
The server never sees $\nabla F_k(w_t)$; it uses $g_k = L\,(w_t - w_t^k)$ from above, and the reported loss for $F_k(w_t)$.
Then

* the gradient of client $k$'s term, $F_k^q \nabla F_k$, becomes $F_k^q\, g_k = d_k$,
* its curvature bound from Step 3 becomes $q F_k^{q-1} \lVert g_k \rVert^2 + L F_k^q = h_k$,
* the step of Step 5 with $\mathcal{L} = \sum_k h_k$ becomes $w_{t+1} = w_t - \frac{\sum_k d_k}{\sum_k h_k}$, the update above.

So $h_k$ is not a heuristic: it is the bound of Step 3 with the estimated gradient, and dividing by $\sum_k h_k$ is the safe step $\frac{1}{\mathcal{L}}$ of the descent lemma.
With $q = 0$ the first term vanishes, $h_k = L$, and the step is $\frac{1}{KL}$ on the summed gradients, an ordinary gradient step on the average of the $F_k$.
The weights $p_k$ of the objective do not appear: in the paper the clients are *sampled* with probability $p_k$, which already gives each client its weight on average, and Flower averages the participating clients uniformly.

**Two consequences:**

* **$q = 0$ is not exactly our FedAvg.** Then $h_k = L$ and $p_k = 1/K$: every client counts the same, regardless of its dataset size $n_k$.
* **`qfedavg-client-lr` sets the step size.** A small value means a large $L$, and since $\lVert g_k \rVert^2$ contains $L^2$, the shrinking term dominates and the step shrinks roughly like $1/L$.
  This is why our Adam learning rate (0.001, so $L = 1000$) would make the global model barely move, and why the default is 1.0.


To **measure** fairness, compare per-client metrics: evaluate the final model on every `client_<i>.npz` and report the worst client, or the standard deviation across clients, next to the mean.

The client-side evaluation metrics in `metrics.json` are averaged over clients, so they hide exactly this.

## 5. Privacy: central differential privacy

Setting `dp-noise-multiplier > 0` wraps **any** strategy in
`DifferentialPrivacyServerSideFixedClipping`:

1. each client update $\Delta^k$ is clipped to L2 norm $\lVert \Delta^k \rVert_2 \leq C$, with $C$ = `dp-clipping-norm`,
2. Gaussian noise with standard deviation $\frac{\sigma C}{K}$ is added to the aggregate, with $\sigma$ = `dp-noise-multiplier`,
3. the clients are averaged with **equal** weights instead of by dataset size, as in DP-FedAvg.
   Otherwise one large client could dominate the average and the privacy analysis would not hold.

### What the noise does to the server's weights

For FedAvg, one DP round computes:

$$
\tilde{\Delta}^k = \Delta^k \cdot \min\!\left(1, \frac{C}{\lVert \Delta^k \rVert_2}\right),
\qquad
w_{t+1} = w_t + \frac{1}{K} \sum_{k=1}^{K} \tilde{\Delta}^k + \xi_t,
\qquad
\xi_t \sim \mathcal{N}\!\left(0, \left(\frac{\sigma C}{K}\right)^{2} I_d\right)
$$

* The norm $\lVert \Delta^k \rVert_2$ is taken over **all** layers flattened into one vector of $d$ numbers, so clipping shrinks the whole update by one factor and keeps its direction.
* $\xi_t$ is a fresh noise vector of the same shape as the model: every one of the $d$ entries of the `state_dict` (each weight and each bias) gets its own independent sample from $\mathcal{N}(0, (\sigma C / K)^2)$, and new samples are drawn every round.
* Flower adds $\xi_t$ to the aggregated **weights** $w_{t+1}$, not to the update. That is the same thing: $w_t$ is the model everybody already received, so adding noise to $w_t + \text{mean update}$ is adding it to the mean update.
* The server keeps the noisy $w_{t+1}$: it is sent to the clients for the next round, evaluated, and saved as the final model. There is no "clean" copy anywhere: the noise of every round stays in the model unless later training rounds undo it.
* Other strategies (FedMedian, Krum, FedAdam, ...) aggregate the clipped models their own way, and the same $\xi_t$ is added to whatever they return.

**Why the standard deviation is $\sigma C / K$.** Adding or removing one client changes the mean $\frac{1}{K} \sum_k \tilde{\Delta}^k$ by at most $C / K$, because its clipped update has norm at most $C$.
This bound is the *sensitivity* of the mean. The Gaussian mechanism hides any change of that size by adding noise whose standard deviation is the sensitivity times the noise multiplier $\sigma$.
A larger $\sigma$ means more noise per unit of sensitivity, hence a smaller $\varepsilon$.

**Why it hurts so much here.** The signal is the mean update, whose norm is at most $C$.
The noise vector has norm about $\frac{\sigma C}{K} \sqrt{d}$, because its $d$ independent entries add up in squares.
Our CNN on 28×28 DermaMNIST has $d \approx 54\,000$ numbers, so $\sqrt{d} \approx 233$; with $\sigma = 1$, $C = 1$, $K = 5$ the noise vector is about $0.2 \cdot 233 \approx 47$ times longer than the largest possible update.
Because the noise points in a random direction it does less damage than that ratio suggests, which is why $\sigma = 0.1$ still trains, but from $\sigma = 0.5$ on it dominates ([table below](#privacy-utility-table)).
The only factor that shrinks the noise without weakening privacy is $K$, the number of clients averaged per round.

To see this on a picture, open [`dp_noise_explorer.html`](visualisations/dp_noise_explorer.html) in a browser: it draws a model update as a weight map and shows how much of it survives the noise for your $\sigma$, $K$, $C$ and $d$.
It also compares central DP (noise $\frac{\sigma C}{K}$) with noise added on every client (the average keeps $\frac{\sigma C}{\sqrt{K}}$, because independent noises only partly cancel).

```bash
bash scripts/run_simulation.sh data/partitions/dirichlet "dp-noise-multiplier=1.0 dp-clipping-norm=1.0"
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='fedmedian' dp-noise-multiplier=1.0"   # DP + robustness
```

**The privacy budget $\varepsilon$ is computed for you.** For FedAvg-style strategies (`fedavg`, `fedprox`), the server attaches Flower's Rényi-DP accountant (needs the `flwr[dp]` extra, which is already in `requirements.txt`). It prints the cumulative budget after every round and stores it in `metrics.json` under `"privacy"`:

```text
INFO :      Privacy spent: epsilon=12.301691 at delta=1e-05 after 5 releases
```

### What $\varepsilon$ (and $\delta$) mean

Call $M$ the whole training run, and $M(D)$ what it publishes: the sequence of noisy global models $w_1, \dots, w_T$.
Let $D$ and $D'$ be two federations that differ in **one client**: the same hospitals, except that one of them is added or removed.
Training is $(\varepsilon, \delta)$-differentially private if, for every possible set $S$ of outcomes,

$$
\Pr[M(D) \in S] \;\leq\; e^{\varepsilon} \, \Pr[M(D') \in S] + \delta .
$$

In words: whatever an attacker looks at in the published models, it is at most $e^{\varepsilon}$ times more likely with that client than without it, except with a small probability $\delta$.

* **$\varepsilon$ bounds what an attacker can learn.** If they had some belief about "hospital X took part" before seeing the models, their odds after seeing them can grow by at most a factor $e^{\varepsilon}$. Smaller $\varepsilon$ = stronger privacy; $\varepsilon = 0$ would mean the models reveal nothing about the client.
* **$e^{\varepsilon}$ is what to look at, not $\varepsilon$.** $\varepsilon = 1$ gives a factor $e \approx 2.7$; $\varepsilon = 5.4$ gives $\approx 220$; our $\varepsilon = 12.3$ gives $\approx 220\,000$; $\varepsilon = 355$ gives no bound at all in practice. This is why $1 \leq \varepsilon \leq 10$ is the range usually called meaningful.
* **$\delta$ is the probability that the bound fails.** It must be much smaller than $\frac{1}{K}$, otherwise "leak one client completely with probability $\delta$" would be allowed. We use $\delta = 10^{-5}$, set with `dp-delta`.
* **Why it is a *budget*.** Every round publishes one more noisy model (one "release" in the log), and each release leaks a little. The leaks add up, so $\varepsilon$ only grows with the number of rounds: you *spend* the budget while training. The accountant tracks this sum in Rényi DP, where the composition is tight, and converts it to $(\varepsilon, \delta)$ at the end of each round.
* **$\varepsilon$ does not depend on the data.** It is computed only from $\sigma$, the number of rounds $T$ and $\delta$ ([derivation below](#sigma-to-epsilon)), which is why it is identical for every seed in the table below.
  Clipping is what makes this possible: it caps every client's influence at $C$ whatever the data are.
  It does not depend on $C$ or $K$ either: both scale the noise and the influence of one client by the same factor.
* **The guarantee is client-level.** The neighbouring federations differ by a whole client (hospital), so $\varepsilon$ protects whether that client took part, not just a single patient record. A single patient record is covered too, since changing it only changes that one client's update (at most $2\varepsilon$, because it amounts to removing the old client and adding a new one). Record-level DP with a tighter bound is usually obtained with DP-SGD on each client (see below).

<a id="sigma-to-epsilon"></a>

### From $\sigma$ to $\varepsilon$, step by step

There is a formula, and it is short.
Flower's accountant (`RdpAccountant`, a wrapper around Google's `dp-accounting` package) does exactly the steps below.

**Step 0: one round is a Gaussian mechanism.**
Round $t$ publishes $w_{t+1} = w_t + \frac{1}{K}\sum_k \tilde{\Delta}^k + \xi_t$ with $\xi_t \sim \mathcal{N}(0, s^2 I_d)$ and $s = \frac{\sigma C}{K}$.
Adding or removing one client moves the mean by at most the sensitivity $S = \frac{C}{K}$ (the denominator is kept at $K$).
So the noise is exactly $\sigma$ times the sensitivity: $s = \sigma S$.

**Step 1: the privacy loss of one round, in Rényi DP.**
Rényi DP measures how distinguishable the outputs are with and without the client using the Rényi divergence of order $\alpha > 1$.
For two Gaussians with the same covariance $s^2 I$ and means $\mu, \mu'$ it has a closed form:

$$
D_\alpha\big(\mathcal{N}(\mu, s^2 I) \,\Vert\, \mathcal{N}(\mu', s^2 I)\big) = \frac{\alpha\, \lVert \mu - \mu' \rVert^2}{2 s^2} \;\leq\; \frac{\alpha S^2}{2 \sigma^2 S^2} = \frac{\alpha}{2\sigma^2} .
$$

$C$ and $K$ cancel here: one round costs $\frac{\alpha}{2\sigma^2}$, whatever the clipping norm and the number of clients.

**Step 2: $T$ rounds add up.**
Rényi DP composes by plain addition, so after $T$ rounds (releases):

$$
\varepsilon_{\text{RDP}}(\alpha) = \frac{T\,\alpha}{2\sigma^2} .
$$

**Step 3: convert to $(\varepsilon, \delta)$.**
For every order $\alpha > 1$ the run is $(\varepsilon, \delta)$-DP with (Canonne, Kamath and Steinke, 2020, the conversion `dp-accounting` uses):

$$
\varepsilon(\alpha) = \frac{T\,\alpha}{2\sigma^2} + \ln\!\Big(1 - \frac{1}{\alpha}\Big) - \frac{\ln \delta + \ln \alpha}{\alpha - 1},
\qquad
\varepsilon = \min_{\alpha > 1} \varepsilon(\alpha) .
$$

The first term grows with $\alpha$ and the last one shrinks, so there is a best order in between.
The accountant tries a fixed list of orders ($1.1, 1.2, \dots, 10.9$, then $11, \dots, 63$, then $128, 256, 512, 1024$) and keeps the smallest result.

**Step 4: check against the log.**
$\sigma = 1$, $T = 5$, $\delta = 10^{-5}$; the best order is $\alpha = 3$:

$$
\varepsilon = \frac{5 \cdot 3}{2} + \ln\frac{2}{3} - \frac{\ln 10^{-5} + \ln 3}{2} = 7.5 - 0.405 + \frac{11.513 - 1.099}{2} = 12.302 ,
$$

which is the `epsilon=12.301691` printed above.
The same formula gives every $\varepsilon$ in the [table below](#privacy-utility-table): 354.9, 30.1, 12.3 and 5.4 for $\sigma = 0.1, 0.5, 1, 2$.

**Step 5: a closed form to reason with.**
Dropping the two small terms, $\ln(1 - 1/\alpha)$ and $\frac{\ln \alpha}{\alpha - 1}$, gives the classic conversion $\varepsilon(\alpha) = \frac{T\alpha}{2\sigma^2} + \frac{\ln(1/\delta)}{\alpha - 1}$, slightly looser.
Setting its derivative to zero gives $\alpha^\star = 1 + \sigma\sqrt{2\ln(1/\delta)/T}$ and

$$
\varepsilon \;\approx\; \frac{T}{2\sigma^2} + \frac{\sqrt{2\,T \ln(1/\delta)}}{\sigma} .
$$

For $\sigma = 1$, $T = 5$, $\delta = 10^{-5}$: $2.5 + 10.7 = 13.2$, against the exact 12.3.
What it tells you about the hyperparameters:

* **$\sigma$**: for $\sigma \gtrsim 1$ the second term dominates and $\varepsilon \propto \frac{1}{\sigma}$: doubling the noise halves $\varepsilon$. For small $\sigma$ the first term takes over and $\varepsilon$ explodes like $\frac{1}{\sigma^2}$ (355 at $\sigma = 0.1$).
* **$T$**: $\varepsilon$ grows like $\sqrt{T}$ (and like $T$ when $\sigma$ is small). Four times more rounds cost about twice the budget.
* **$\delta$**: enters only through $\sqrt{\ln(1/\delta)}$; going from $10^{-5}$ to $10^{-7}$ costs about 18 % more $\varepsilon$.
* **$C$ and $K$**: absent. They decide how much noise lands on each weight (utility, see above), not the guarantee.
* **Inverting it**: to reach a target $\varepsilon$ in $T$ rounds you need roughly $\sigma \approx \frac{\sqrt{2T\ln(1/\delta)}}{\varepsilon}$ (when $\varepsilon$ is not tiny). For $\varepsilon = 1$, $T = 5$, $\delta = 10^{-5}$ that is $\sigma \approx 11$, i.e. a noise of $\frac{11\,C}{K}$ per weight, far above what 5 clients can absorb.

$K$ would enter $\varepsilon$ only with *client sampling*: if each round picked $K$ clients at random out of a larger population $N$, a client would take part with probability $\frac{K}{N}$ and the guarantee would get much stronger ("privacy amplification by subsampling").
Our runs use every client in every round, so the accountant is configured with `SamplingMethod.NO_AMPLIFICATION` in `build_accountant()`.

Other strategies still get the noise, but without accounting; a `[DP]` message tells you so.

<a id="privacy-utility-table"></a>

Same setup as [above](#experiment-1-attacker-out-of-5-clients) (5 IID clients, 5 rounds, $C = 1.0$, $\delta = 10^{-5}$):

| $\sigma$ (noise multiplier) | $\varepsilon$ after 5 rounds | Val bal. acc. | Test acc. | Test macro-F1 |
|---|---|---|---|---|
| 0 (no DP) | $\infty$ | 0.312 ± 0.041 | 0.726 ± 0.005 | 0.352 ± 0.028 |
| 0.1 | 354.9 | 0.274 ± 0.014 | 0.683 ± 0.019 | 0.282 ± 0.011 |
| 0.5 | 30.1 | 0.140 ± 0.006 | 0.261 ± 0.266 | 0.084 ± 0.041 |
| 1.0 | 12.3 | 0.153 ± 0.024 | 0.245 ± 0.341 | 0.068 ± 0.051 |
| 2.0 | 5.4 | 0.147 ± 0.005 | 0.237 ± 0.363 | 0.057 ± 0.054 |

(Mean ± std over seeds 1, 2, 3.
$\varepsilon$ is the same for every seed: it depends only on $\sigma$, the number of rounds and $\delta$, not on the data.
The huge spread of the test accuracy for $\sigma \geq 0.5$ has a simple cause: the noise pushes the model to predict mostly one class (39–98 % of all images), and *which* class depends on the seed.
With seed 2 it is the majority class (nevi), so accuracy looks fine (0.57–0.66); with seeds 1 and 3 it is a rare class (0.02–0.11).
Balanced accuracy and macro-F1 show that all of them are useless.)

**The privacy–utility trade-off is brutal with few clients.** The only setting that keeps a useful model has $\varepsilon \approx 355$, which promises essentially nothing; In the range $\varepsilon \in [1, 10]$, the model is destroyed by the privacy noise.

The noise is divided by $K = 5$ only. Real DP federated learning averages over hundreds or thousands of clients per round, and $\varepsilon$ also grows with every extra round.

**Ideas for the report:**
* Plot accuracy against $\varepsilon$
* Vary the clipping norm
* Explain *why* 5 clients cannot reach a useful $\varepsilon$
* Compare with **local DP** (DP-SGD on every client, e.g. with [Opacus](https://opacus.ai/), which protects individual patients) or Flower's client-side variants (`DifferentialPrivacyClientSideFixedClipping`, adaptive clipping).  See the [Flower DP guide](https://flower.ai/docs/framework/explanation-differential-privacy.html).

---

## Choosing a strategy (cheat sheet)

| Situation | Try first |
|---|---|
| IID or mildly non-IID, honest clients | `fedavg` |
| Strong label skew / pathological split | `fedprox`, `fedavgm`, `fedadam` **(Tunable!)** |
| Suspected faulty or malicious clients, noisy labels | `fedtrimmedavg`, `fedmedian`, `krum` |
| Small clients are neglected | `qfedavg` |
| Must hide which clients took part / protect records | DP wrapper ($\varepsilon$ is reported); local DP-SGD for record-level privacy |

**Mandatory baselines**: Always compare against **FedAvg** and against a **centralised** model trained on the union of all clients' data. Run several seeds, and report balanced accuracy / macro-F1 / task specific (weighted per rarity and sample size) quantitative metrics, not only accuracy.

---

## Writing your own strategy

Subclass an existing strategy and override the step you want to change.

This example logs every client's training loss before the normal FedAvg aggregation:

```python
from flwr.serverapp.strategy import FedAvg

class FedAvgWithLogging(FedAvg):
    """FedAvg that prints every client's training loss before aggregating."""

    def aggregate_train(self, server_round, replies):
        replies = list(replies)  # we iterate twice
        for msg in replies:
            if msg.has_content():
                loss = msg.content["metrics"]["train_loss"]
                print(f"round {server_round} | node {msg.metadata.src_node_id} | train_loss={loss:.3f}")
        return super().aggregate_train(server_round, replies)
```

Put it in `server_app.py` and return it from `build_strategy()`. Useful methods to override:

| Method | Runs | Typical use |
|---|---|---|
| `configure_train` | before each round | choose clients, send per-round config (lr schedule, ...) |
| `aggregate_train` | after training | your own aggregation rule, detect outliers, reputation scores |
| `configure_evaluate` / `aggregate_evaluate` | evaluation phase | custom client-side metrics |

Look at the source of the built-in strategies for inspiration
(`python -c "import inspect, flwr.serverapp.strategy as s; print(inspect.getsource(s.FedTrimmedAvg))"`).

## References

* [McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017](https://arxiv.org/abs/1602.05629)
* [Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), MLSys 2020](https://arxiv.org/abs/1812.06127)
* [Hsu et al., *Measuring the Effects of Non-Identical Data Distribution* (FedAvgM), 2019](https://arxiv.org/abs/1909.06335)
* [Reddi et al., *Adaptive Federated Optimization* (FedAdam/FedYogi), ICLR 2021](https://arxiv.org/abs/2003.00295)
* [Yin et al., *Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates* (median, trimmed mean), ICML 2018](https://arxiv.org/abs/1803.01498)
* [Blanchard et al., *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent* (Krum), NeurIPS 2017](https://arxiv.org/abs/1703.02757)
* [Li et al., *Fair Resource Allocation in Federated Learning* (q-FedAvg), ICLR 2020](https://arxiv.org/abs/1905.10497)
* [McMahan et al., *Learning Differentially Private Recurrent Language Models* (DP-FedAvg), ICLR 2018](https://arxiv.org/abs/1710.06963)
