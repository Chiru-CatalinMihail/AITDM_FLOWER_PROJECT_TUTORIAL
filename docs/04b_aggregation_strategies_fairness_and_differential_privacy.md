# 4. Aggregation strategies - Fairness and Differential Privacy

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

Let's ignore the left term, based on $\lVert g_k \rVert^2$ in $h_k$ for a moment, and follow the update:

Without that term, $h_k = L\,F_k^{\,q}$.
Summing over clients, and calling the sum of the powered losses $S = \sum_j F_j^{\,q}$:

$$
\sum_k h_k = L \sum_k F_k^{\,q} = L\,S
$$

In the numerator, express $d_k = L\,F_k^{\,q}\,(-\Delta^k)$:

$$
\sum_k d_k = \sum_k L\,F_k^{\,q}\,(-\Delta^k) = L \sum_k F_k^{\,q}\,(w_t - w_t^k)
$$

We apply the division, the $L$ in the numerator cancels the $L$ in the denominator, and $S$ goes inside the sum (it is the same number for every $k$):

$$
\frac{\sum_k d_k}{\sum_k h_k} = \frac{L \sum_k F_k^{\,q}\,(w_t - w_t^k)}{L\,S} = \sum_k \frac{F_k^{\,q}}{S}\,(w_t - w_t^k) = \sum_k p_k\,(w_t - w_t^k)
$$

where we named the fraction $p_k = \frac{F_k^{\,q}}{S}$.

Now, plug into the update and split the sum. We can take $w_t$ out of the first term because it is independent of $k$.

$$
w_{t+1} = w_t - \sum_k p_k\,(w_t - w_t^k) = w_t - \sum_k p_k\, w_t + \sum_k p_k\, w_t^k = w_t - w_t \sum_k p_k  + \sum_k p_k\, w_t^k 
$$

Now, let's see to whom  $\sum_k p_k$ adds up? We can think about the fact that we have a sum of proportions divided by their entire sum (like in probabilities, so everything adds up to 1), or algebraically, we derive:

$$
\sum_k p_k = \sum_k \frac{F_k^{\,q}}{S} = \frac{1}{S}\sum_k F_k^{\,q} = \frac{S}{S} = 1
$$

So the first two terms are $w_t - w_t = 0$ and the old server model disappears.
What is left is:

$$
w_{t+1} = \sum_k p_k\, w_t^k \qquad\text{with}\qquad p_k = \frac{F_k^{\,q}}{\sum_j F_j^{\,q}}
$$

A weighted average of the client models in which client $k$'s weight grows with $F_k^{\,q}$.

The $\lVert g_k \rVert^2$ term only makes $\sum_k h_k$ larger, so it **shrinks** the step from $w_t$ towards that average.
It is a safety margin from the analysis (q-FFL's objective is less smooth than FedAvg's), and it grows when the clients moved far from $w_t$.

### How was $h_k$ obtained, in steps

$h_k$ is an upper bound on the curvature (the Hessian) of client $k$'s term of the q-FFL objective, and $\frac{1}{\sum_k h_k}$ is the step size that this bound makes safe.

**Assumption: every $F_k$ is $\mathcal{L}$-smooth.**
Its gradient is $\mathcal{L}$-Lipschitz, $\lVert \nabla F_k(w) - \nabla F_k(v) \rVert \leq L \lVert w - v \rVert \;\;\forall w, v$.
For a twice differentiable $F_k$ this is the same as an upper bound on the Hessian, $\lVert \nabla^2 F_k(w) \rVert \leq L$, where $\lVert \cdot \rVert$ of a matrix is its spectral norm (its largest absolute eigenvalue). Because $\lVert w - v \rVert > 0$, we can write the inequality as 
$$
\frac{\lVert \nabla F_k(w) - \nabla F_k(v) \rVert}{\lVert w - v \rVert} \leq L \;\;\forall w, v \underset{w \to v}{\implies} \lVert \nabla^2 F_k(w) \rVert \leq L \;\;\forall w.
$$
$L$ is the same constant as in `qfedavg-client-lr` $= \frac{1}{L}$.
We also use $F_k \geq 0$, which holds for a loss.

**Step 1: the gradient of the client's term.**
Client $k$ contributes $f_k(w) = \frac{1}{q+1} F_k^{q+1}(w)$ to the objective.
The chain rule gives

$$
\nabla f_k(w) = F^{q}_k(w)\, \nabla F_k(w) .
$$

**Step 2: its Hessian.**
Differentiate again with the product rule: the scalar factor $F_k^q$ has gradient $q F_k^{q-1}(w) \nabla F_k(w)$, and the vector $\nabla F_k$ has Jacobian $\nabla^2 F_k(w)$:

$$
\nabla^2 f_k(w) = q\, F^{\,q-1}_k(w)\; \nabla F_k(w) \,\nabla F_k(w)^{\top} \;+\; F_k^{\,q}(w)\; \nabla^2 F_k(w) .
$$

**Step 3: bound the Hessian (the inequality that gives $h_k$).**
Take the spectral norm and use three facts:

* the triangle inequality, $\lVert A + B \rVert \leq \lVert A \rVert + \lVert B \rVert$ (the coefficients $q F_k^{q-1}(w)$ and $F_k^q(w)$ are $\geq 0$, so they come out of the norm unchanged);
* $\lVert u u^{\top} \rVert = \lVert u \rVert^2$ for any vector $u$: $u u^{\top}$ has rank one, its only non-zero eigenvalue is $\lVert u \rVert^2$ with eigenvector $u$, because $(u u^{\top}) u = u\,(u^{\top} u)$;
* $\lVert \nabla^2 F_k (w)\rVert \leq L$, the assumption.

$$
\lVert \nabla^2 f_k(w) \rVert
\;\leq\; q\, F_k^{\,q-1}(w) \lVert \nabla F_k(w) \,\nabla F_k(w)^{\top} \rVert + F_k^{\,q}(w) \lVert \nabla^2 F_k(w) \rVert \le
\;\; q\, F^{\,q-1}_k(w) \lVert \nabla F_k(w) \rVert^2 + F_k^{\,q}(w)\,L .
$$

The right-hand side, evaluated at the current model $w_t$, is the Lipschitz constant of $\nabla f_k$ near $w_t$.
It is only *local*: it depends on $w$ through $F_k(w)$ and $\nabla F_k(w)$, so the paper assumes it holds in a neighbourhood of $w_t$, which is where the next step lands.
Its first term is why q-FFL's objective is less smooth than FedAvg's: the curvature grows with the client's loss and the length of its gradient.

**Step 4: the whole objective.**
The Hessian of a sum is the sum of the Hessians, so by the triangle inequality again $\sum_k f_k$ has a gradient that is Lipschitz with constant at most $\sum_k \big( q F_k^{q-1} \lVert \nabla F_k \rVert^2 + L F_k(w)^q \big)$.

**Step 5: why the step size is one over that constant (the descent lemma).**
If $\nabla f$ is $\mathcal{L}$-Lipschitz, Taylor's theorem bounds $f$ by a parabola around $w$:

$$
f(v) \;\leq\; f(w) + \nabla f(w)^{\top} (v - w) + \frac{\mathcal{L}}{2} \lVert v - w \rVert^2 .
$$

Plug in a gradient step $v = w - \eta \nabla f(w)$, one term at a time.

The step moves the model by the displacement:

$$
v - w = -\eta\, \nabla f(w)
$$

Substitute it in every difference, and use that a vector dotted with itself is its squared length, $a^{\top} a = \lVert a \rVert^2$:

$$
\nabla f(w)^{\top} (v - w) = -\eta\, \nabla f(w)^{\top} \nabla f(w) = -\eta\, \lVert \nabla f(w) \rVert^2
$$

 $\eta$ is a scalar, so its squared length is taken out of the norm as $\eta^2$:

$$
\frac{\mathcal{L}}{2} \lVert v - w \rVert^2 = \frac{\mathcal{L}}{2} \lVert -\eta\, \nabla f(w) \rVert^2 = \frac{\mathcal{L}\eta^2}{2}\, \lVert \nabla f(w) \rVert^2
$$

*Put both back into the bound.* Both terms contain $\lVert \nabla f(w) \rVert^2$, so they combine:

$$
f(v) \;\leq\; f(w) - \eta\, \lVert \nabla f(w) \rVert^2 + \frac{\mathcal{L}\eta^2}{2}\, \lVert \nabla f(w) \rVert^2 = f(w) - \Big(\eta - \frac{\mathcal{L}\eta^2}{2}\Big) \lVert \nabla f(w) \rVert^2
$$

*Factor out $\eta$* from the bracket, $\eta - \frac{\mathcal{L}\eta^2}{2} = \eta\big(1 - \frac{\mathcal{L}\eta}{2}\big)$, and write $v$ out in full:

$$
f\big(w - \eta \nabla f(w)\big) \;\leq\; f(w) - \eta \Big(1 - \frac{\mathcal{L}\eta}{2}\Big) \lVert \nabla f(w) \rVert^2 .
$$

As $\eta > 0$, the loss is guaranteed to go down if $ 1- \frac{\mathcal{L}\eta}{2} > 0 \iff \eta < \frac{2}{\mathcal{L}}$, and the guaranteed decrease is largest at $\eta = \frac{1}{\mathcal{L}}$, where it is $\frac{1}{2\mathcal{L}} \lVert \nabla f \rVert^2$.

**Step 6: plug in what the server can estimate.**
The server never sees $\nabla F_k(w_t)$; it uses $g_k = L\,(w_t - w_t^k)$ from above, and the reported loss for $F_k(w_t)$.
Then

* the gradient of client $k$'s term, $F_k^q \nabla F_k$, becomes $F_k^q\, g_k = d_k$,
* its curvature bound from Step 3 becomes $q F_k^{q-1} \lVert g_k \rVert^2 + L F_k^q = h_k$,
* the step of Step 5 with $\mathcal{L} = \sum_k h_k$ becomes $w_{t+1} = w_t - \frac{\sum_k d_k}{\sum_k h_k}$, the update above.

So $h_k$ represents the bound of Step 3 with the estimated gradient, and dividing by $\sum_k h_k$ is the safe step $\frac{1}{\mathcal{L}}$ of the descent lemma.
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

0. K clients participate in the round.
1. each client update $\Delta^k$ is clipped to $L_2$ norm $\lVert \Delta^k \rVert_2 \leq C$, with $C$ = `dp-clipping-norm`,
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
* Flower adds $\xi_t$ to the aggregated weights $w_{t+1}$ that the strategy returns.
  For FedAvg this is equivalent to noising the mean update $\bar\Delta = \frac{1}{K} \sum_k \tilde{\Delta}^k$, since $(w_t + \bar\Delta) + \xi_t = w_t + (\bar\Delta + \xi_t)$ and every client already knows $w_t$.
* The noisy $w_{t+1}$ is the new global model: it is sent to the clients, evaluated, and saved.
  No clean copy is kept, so each round's noise stays in the model unless later training undoes it.
* Other strategies (FedMedian, Krum, FedAdam, ...) aggregate the clipped models their own way, and the same $\xi_t$ is added to whatever they return.

**Why the standard deviation is $\sigma C / K$.** Adding or removing one client changes the mean $\frac{1}{K} \sum_k \tilde{\Delta}^k$ by at most $C / K$, because its clipped update has norm at most $C$. This bound is the *sensitivity* of the mean.
The Gaussian mechanism hides any change of that size by adding noise whose standard deviation is the sensitivity times the noise multiplier $\sigma$.
A larger $\sigma$ means more noise per unit of sensitivity, hence a smaller $\varepsilon$.

**Why it hurts in our current setup:**
The signal is the mean update, whose norm is at most $C$.
The noise vector has norm about $\frac{\sigma C}{K} \sqrt{d}$, because its $d$ independent entries add up in squares.
Our CNN on 28×28 DermaMNIST has $d \approx 54\,000$ numbers, so $\sqrt{d} \approx 233$; with $\sigma = 1$, $C = 1$, $K = 5$ the noise vector is about $\frac{233}{5} \approx 47$ times bigger than the largest possible update.
Because the noise points in a random direction it does less damage than that ratio suggests, which is why $\sigma = 0.1$ still trains, but from $\sigma = 0.5$ on it dominates ([table below](#privacy-utility-table)).
The only factor that shrinks the noise without weakening privacy is $K$, the number of clients averaged per round.

To see this on a picture, open [`dp_noise_explorer.html`](visualisations/dp_noise_explorer.html) in a browser: it draws a model update as a weight map and shows how much of it survives the noise for the chosen $\sigma, K, C$ and $d$.
It also compares central DP (noise $\frac{\sigma C}{K}$) with noise added on every client (the average keeps $\frac{\sigma C}{\sqrt{K}}$, because independent noises only partly cancel).

```bash
bash scripts/run_simulation.sh data/partitions/dirichlet "dp-noise-multiplier=1.0 dp-clipping-norm=1.0"
bash scripts/run_simulation.sh data/partitions/dirichlet "strategy='fedmedian' dp-noise-multiplier=1.0"   # DP + robustness
```

**The privacy budget $\varepsilon$ is already computed.** For FedAvg-style strategies (`fedavg`, `fedprox`), the server attaches Flower's Rényi-DP accountant (needs the `flwr[dp]` extra, which is already in `requirements.txt`). It prints the cumulative budget after every round and stores it in `metrics.json` under `"privacy"`:

```text
INFO :      Privacy spent: epsilon=12.301691 at delta=1e-05 after 5 releases
```

### What $\varepsilon$ and $\delta$ mean

Call $M$ the whole training run, and $M(D)$ what it publishes: the sequence of noisy global models $w_1, \dots, w_T$.
Let $D$ and $D'$ be two federations that differ in **one client**.
Training is $(\varepsilon, \delta)$-differentially private if, for every possible set $S$ of outcomes,

$$
\Pr[M(D) \in S] \;\leq\; e^{\varepsilon} \, \Pr[M(D') \in S] + \delta .
$$

In words: whatever an attacker looks at in the published models, it is at most $e^{\varepsilon}$ times more likely with that client than without it, except with a small probability $\delta$.

* **$\varepsilon$ bounds what an attacker can learn.** If they had some belief about "hospital X took part" before seeing the models, their odds after seeing them can grow by at most a factor $e^{\varepsilon}$. Smaller $\varepsilon$ = stronger privacy; with $\varepsilon = 0$ meaning that the models reveal nothing about the client.
* **$e^{\varepsilon}$ is the scalar that tells how likely the federation's privacy is compromised.** $\varepsilon = 1$ gives a factor $e \approx 2.7$; $\varepsilon = 5.4$ gives $\approx 220$; our $\varepsilon = 12.3$ gives $\approx 220\,000$; $\varepsilon = 355$ gives no bound at all in practice. This is why $1 \leq \varepsilon \leq 10$ is the range usually called meaningful.
* **$\delta$ is the probability that the bound fails.** It must be much smaller than $\frac{1}{K}$, otherwise "leak one client completely with probability $\delta$" would be allowed. We use $\delta = 10^{-5}$, set with `dp-delta`.
* **Why it is a *budget*.** Every round publishes one more noisy model (one "release" in the log), and each release leaks a little. The leaks add up, so $\varepsilon$ only grows with the number of rounds: you *spend* the budget while training. The accountant tracks this sum in Rényi DP, where the composition is tight, and converts it to $(\varepsilon, \delta)$ at the end of each round.
* **$\varepsilon$ does not depend on the data.** It is computed only from $\sigma$, the number of rounds $T$ and $\delta$ ([derivation below](#sigma-to-epsilon)), which is why it is identical for every seed in the table below.
  Clipping is what makes this possible: it caps every client's influence at $C$ regardless of the data.
  It does not depend on $C$ or $K$ either: both scale the noise and the influence of one client by the same factor.

<a id="sigma-to-epsilon"></a>

### From $\sigma$ to $\varepsilon$, step by step

Flower's accountant (`RdpAccountant`, a wrapper around Google's `dp-accounting` package) does the steps below.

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
Step 2 does not give one Rényi guarantee but a whole family of them, one for each order $\alpha > 1$, and all of them hold at the same time.
Each one can be turned into a standard $(\varepsilon, \delta)$ guarantee for the $\delta$ we chose, which gives a different $\varepsilon(\alpha)$ for each order.
Since every one of these guarantees is true, we are free to report the smallest $\varepsilon$.
The conversion formula is from Canonne, Kamath and Steinke (2020), and it is the one `dp-accounting` uses:

$$
\varepsilon(\alpha) = \frac{T\,\alpha}{2\sigma^2} + \ln\!\Big(1 - \frac{1}{\alpha}\Big) - \frac{\ln \delta + \ln \alpha}{\alpha - 1},
\qquad
\varepsilon = \min_{\alpha > 1} \varepsilon(\alpha) .
$$

The first term grows with $\alpha$ and the last one shrinks, so there is a best order in between.
The accountant tries a fixed list of orders ($1.1, 1.2, \dots, 10.9$, then $11, 12, 13 \dots, 63$, then $128, 256, 512, 1024$) and keeps the smallest result.

**Step 4: check against the log.**
$\sigma = 1$, $T = 5$, $\delta = 10^{-5}$; the best order is $\alpha = 3$:

$$
\varepsilon = \frac{5 \cdot 3}{2} + \ln\frac{2}{3} - \frac{\ln 10^{-5} + \ln 3}{2} = 7.5 - 0.405 + \frac{11.513 - 1.099}{2} = 12.302 ,
$$

which is the `epsilon=12.301691` printed above.
The same formula gives every $\varepsilon$ in the [table below](#privacy-utility-table): 354.9, 30.1, 12.3 and 5.4 for $\sigma = 0.1, 0.5, 1, 2$.

**Step 5: a closed form to reason with.**
Dropping the two small terms, $\ln(1 - \frac{1}{\alpha})$ and $\frac{\ln \alpha}{\alpha - 1}$, gives the classic conversion $\varepsilon(\alpha) = \frac{T\alpha}{2\sigma^2} + \frac{\ln(1/\delta)}{\alpha - 1}$, slightly looser.
Setting its derivative to zero gives $\alpha^\star = 1 + \sigma\sqrt{2\ln(1/\delta)/T}$ and

$$
\varepsilon \;\approx\; \frac{T}{2\sigma^2} + \frac{\sqrt{2\,T \ln(1/\delta)}}{\sigma} .
$$

For $\sigma = 1$, $T = 5$, $\delta = 10^{-5}$: $2.5 + 10.7 = 13.2$, against the exact 12.3.
What it tells us about the hyperparameters:

* **$\sigma$**: for $\sigma \gtrsim 1$ the second term dominates and $\varepsilon \propto \frac{1}{\sigma}$: doubling the noise halves $\varepsilon$. For small $\sigma$ the first term takes over and $\varepsilon$ explodes like $\frac{1}{\sigma^2}$ (355 at $\sigma = 0.1$).
* **$T$**: $\varepsilon$ grows like $\sqrt{T}$ when $\sigma$ is large and like $T$ when $\sigma$ is small. Four times more rounds cost about twice the budget.
* **$\delta$**: enters only through $\sqrt{\ln(1/\delta)}$; going from $10^{-5}$ to $10^{-7}$ costs about 18 % more $\varepsilon$.
* **$C$ and $K$**: absent. They decide how much noise lands on each weight, but cancel out in the overall privacy guarantee.
* **Inverting it**: to reach a target $\varepsilon$ in $T$ rounds we need roughly $\sigma \approx \frac{\sqrt{2T\ln(1/\delta)}}{\varepsilon}$ (when $\varepsilon$ is not tiny). For $\varepsilon = 1$, $T = 5$, $\delta = 10^{-5}$ that is $\sigma \approx 11$, i.e. a noise of $\frac{11\,C}{K}$ per weight, far above what 5 clients can absorb.

$K$ would enter $\varepsilon$ only with *client sampling*: if each round picked $K$ clients at random out of a larger population $N$, a client would take part with probability $\frac{K}{N}$ and the guarantee would get much stronger ("privacy amplification by subsampling").
Our runs use every client in every round, so the accountant is configured with `SamplingMethod.NO_AMPLIFICATION` in `build_accountant()`.

Other strategies still get the noise, but without accounting; a `[DP]` message tells us so.

<a id="privacy-utility-table"></a>

For the setup from the last laboratory (5 IID clients, 5 rounds, $C = 1.0$, $\delta = 10^{-5}$):

| $\sigma$ (noise multiplier) | $\varepsilon$ after 5 rounds | Val bal. acc. | Test acc. | Test macro-F1 |
|---|---|---|---|---|
| 0 (no DP) | $\infty$ | 0.312 ± 0.041 | 0.726 ± 0.005 | 0.352 ± 0.028 |
| 0.1 | 354.9 | 0.274 ± 0.014 | 0.683 ± 0.019 | 0.282 ± 0.011 |
| 0.5 | 30.1 | 0.140 ± 0.006 | 0.261 ± 0.266 | 0.084 ± 0.041 |
| 1.0 | 12.3 | 0.153 ± 0.024 | 0.245 ± 0.341 | 0.068 ± 0.051 |
| 2.0 | 5.4 | 0.147 ± 0.005 | 0.237 ± 0.363 | 0.057 ± 0.054 |

(Mean ± std over seeds 1, 2, 3.
The huge spread of the test accuracy for $\sigma \geq 0.5$ has the cause explained above: the noise pushes the model to predict mostly one class (39–98 % of all images), and *which* class depends on the seed.
With seed 2 it is the majority class (nevi), so accuracy looks fine (0.57–0.66); with seeds 1 and 3 it is a rare class (0.02–0.11).

**The privacy–utility trade-off is brutal with few clients.** The only setting that keeps a useful model has $\varepsilon \approx 355$, which promises essentially nothing; In the range $\varepsilon \in [1, 10]$, by looking at the quantitative metrics (Balanced accuracy, macro-F1), we see that the model is destroyed by the privacy noise.

The noise is divided by $K = 5$ only. Real DP federated learning averages over hundreds or thousands of clients per round.

**Ideas for the report:**
* Plot accuracy against $\varepsilon$
* Vary the clipping norm
* Vary the number of clients and show the effect on $\varepsilon$ and model utility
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

## References

* [McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017](https://arxiv.org/abs/1602.05629)
* [Li et al., *Fair Resource Allocation in Federated Learning* (q-FedAvg), ICLR 2020](https://arxiv.org/abs/1905.10497)
* [McMahan et al., *Learning Differentially Private Recurrent Language Models* (DP-FedAvg), ICLR 2018](https://arxiv.org/abs/1710.06963)
* [Canonne, Kamath and Steinke, *The Discrete Gaussian for Differential Privacy*, NeurIPS 2020](https://arxiv.org/abs/2004.00010)
