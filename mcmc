import numpy as np
import matplotlib.pyplot as plt
import emcee
import corner

# MCMC on 17F(g,p)16O: using priors informed by least squares analysis

T = np.array([
    0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100, 0.110, 0.120, 0.130,
    0.140, 0.150, 0.160, 0.180, 0.200, 0.250, 0.300, 0.350, 0.400, 0.450,
    0.500, 0.600, 0.700, 0.800, 0.900, 1.000, 1.250, 1.500, 1.750, 2.000,
    2.500, 3.000, 3.500, 4.000, 5.000, 6.000, 7.000, 8.000, 9.000, 10.000])
rate = np.array([
    4.238e-81, 2.198e-64, 4.384e-53, 6.590e-45, 1.063e-38, 8.147e-34,
    7.274e-30, 1.343e-26, 7.546e-24, 1.687e-21, 1.819e-19, 1.091e-17,
    4.047e-16, 1.802e-13, 2.566e-11, 2.434e-07, 1.358e-04, 1.442e-02,
    5.303e-01, 9.471e+00, 1.010e+02, 4.000e+03, 6.250e+04, 5.359e+05,
    3.039e+06, 1.282e+07, 1.972e+08, 1.401e+09, 6.223e+09, 2.034e+10,
    1.207e+11, 4.380e+11, 1.170e+12, 2.811e+12, 9.969e+12, 2.561e+13,
    5.407e+13, 1.005e+14, 1.720e+14, 2.769e+14])

y = np.log(rate)
sigma = 1.0  

# model, as before
def lnmodel(T, p):
    p1,p2,p3,p4,p5,p6,p7 = p
    return p1 + p2/T + p3/T**(1/3) + p4*T**(1/3) + p5*T + p6*T**(5/3) + p7*np.log(T)

# likelihood (ln)
def lnlikelihood(p, T, y, sigma):
    model = lnmodel(T, p)
    return -0.5 * np.sum(((y - model)/sigma)**2)

def lnprior(p):
    p1, p2, p3, p4, p5, p6, p7 = p

    if (
        -1000        < p1 < 1000 and
        -10      < p2 < 10  and
        -100      < p3 < 100   and
        -100       < p4 < 100   and
        -1       < p5 < 1   and
        -1e-1   < p6 < 1e-1 and
        -10        < p7 < 10
    ):
        return 0.0   # log(1)
    return -np.inf


# posterior (ln)
def lnposterior(p, T, y, sigma):
    lp = lnprior(p)
    if not np.isfinite(lp):
        return -np.inf
    return lp + lnlikelihood(p, T, y, sigma)

# run MCMC: see https://emcee.readthedocs.io/en/stable/
ndim = 7
nwalkers = 50
p0 = np.random.rand(nwalkers, ndim) * 1e-1  # rand start

sampler = emcee.EnsembleSampler(nwalkers, ndim, lnposterior, args=(T, y, sigma))
sampler.run_mcmc(p0, 20000, progress=True);

samples = sampler.get_chain(discard=5000, thin=10, flat=True)

# median params
medparams = np.median(samples, axis=0)
print("Median parameter values:")
for i,p in enumerate(medparams):
    print(f"p{i+1} = {p:.3e}")

# corner plots
fig_corner = corner.corner(samples, labels=[f"p{i+1}" for i in range(ndim)], show_titles=True)
plt.savefig('corner', dpi=300, bbox_inches='tight')
plt.show()

# fit plots
Tplot = np.logspace(np.log10(T.min()), np.log10(T.max()), 300)
lnRfit = lnmodel(Tplot, medparams)

fig, ax = plt.subplots(figsize=(8,5))
ax.loglog(T, rate, 'o', label='rate')
ax.loglog(Tplot, np.exp(lnRfit), '-', label='MCMC median fit', color='red')
ax.set_xlabel("T (GK)")
ax.set_ylabel("reaction rate")
ax.legend()
plt.savefig('MCMC.png', dpi=300, bbox_inches='tight')
plt.show()

# plot trace function

chain = sampler.get_chain()  
fig, axes = plt.subplots(ndim, figsize=(10, 12), sharex=True)

for i in range(ndim):
    ax = axes[i]
    ax.plot(chain[:, :, i], color="black", alpha=0.3)
    ax.set_ylabel(f"p{i+1}")

axes[-1].set_xlabel("Step number")
plt.tight_layout()
plt.savefig("trace.png", dpi=300)
plt.show()
