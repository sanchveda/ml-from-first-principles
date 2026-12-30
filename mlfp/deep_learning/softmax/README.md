# Softmax

Softmax maps a vector of K real-valued logits z to a probability distribution ŷ over K classes. Each output lies in (0, 1) and the outputs sum to 1. It is used as the output layer in multi-class classification and to compute attention weights in transformers.

Code: [softmax.py](softmax.py)

## Function

<img src="clips/01_formula.png" width="420" alt="Softmax: y_i = e^z_i divided by the sum over k of e^z_k">

## Derivative

Each output depends on every logit through the denominator, so the derivative is a K × K Jacobian.

<img src="clips/02_objective.png" width="380" alt="Objective: find dy_i / dz_j">

Let S be the denominator:

<img src="clips/03_sum.png" width="300" alt="S = sum over k of e^z_k">

Applying the quotient rule, (u/v)′ = (v u′ − u v′) / v², with u = e<sup>z<sub>i</sub></sup> and v = S:

<img src="clips/04_quotient.png" width="560" alt="Quotient rule applied to softmax">

### Case i = j

<img src="clips/05_same_parts.png" width="400" alt="For i = j, both derivatives equal e^z_i">

<img src="clips/06_same_result.png" width="540" alt="Simplifying to the result dy_i/dz_i = y_i - y_i squared">

### Case i ≠ j

<img src="clips/07_diff_parts.png" width="400" alt="For i not equal to j, the first derivative is 0 and the second is e^z_j">

<img src="clips/08_diff_result.png" width="520" alt="Simplifying to the result dy_i/dz_j = -y_i y_j">

### Combined form

<img src="clips/09_two_cases.png" width="560" alt="The two cases together">

Rewriting the first case with ŷ<sub>i</sub>² = ŷ<sub>i</sub>ŷ<sub>j</sub>:

<img src="clips/10_common_term.png" width="560" alt="Pulling the common term y_i y_j out of both cases">

Using the Kronecker delta:

<img src="clips/11_delta.png" width="560" alt="dy_i/dz_j = y_i (delta_ij - y_j)">

### Matrix form

T₁ is a diagonal matrix:

<img src="clips/12_diag.png" width="600" alt="A = diag(y)">

T₂ is an outer product:

<img src="clips/13_outer_entry.png" width="420" alt="B_ij = y_i y_j">

<img src="clips/14_outer.png" width="560" alt="B = y y transpose">

The Jacobian is their difference:

<img src="clips/15_jacobian.png" width="560" alt="J = diag(y) - y y transpose">
