import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 16O(p,g)17F: Least squares

T = np.array([
    0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010,
    0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.018, 0.020, 0.025, 0.030,
    0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100, 0.110, 0.120, 0.130,
    0.140, 0.150, 0.160, 0.180, 0.200, 0.250, 0.300, 0.350, 0.400, 0.450,
    0.500, 0.600, 0.700, 0.800, 0.900, 1.000, 1.250, 1.500, 1.750, 2.000,
    2.500, 3.000, 3.500, 4.000, 5.000, 6.000, 7.000, 8.000, 9.000, 10.000])

rate = np.array([
    0.0, 0.0, 4.338E-41, 1.399E-36, 2.244E-33, 6.230E-31, 5.555E-29,
    2.253E-27, 5.142E-26, 7.595E-25, 7.988E-24, 6.405E-23, 4.117E-22,
    2.203E-21, 1.010E-20, 4.067E-20, 4.770E-19, 3.968E-18, 2.749E-16,
    6.919E-15, 7.513E-13, 2.082E-11, 2.601E-10, 1.943E-09, 1.016E-08,
    4.098E-08, 1.359E-07, 3.865E-07, 9.731E-07, 2.219E-06, 4.659E-06,
    9.131E-06, 1.688E-05, 4.991E-05, 1.266E-04, 8.106E-04, 3.309E-03,
    1.011E-02, 2.528E-02, 5.464E-02, 1.058E-01, 3.126E-01, 7.381E-01,
    1.493E+00, 2.699E+00, 4.482E+00, 1.229E+01, 2.632E+01, 4.806E+01,
    7.863E+01, 1.686E+02, 2.971E+02, 4.591E+02, 7.129E+02, 1.309E+03,
    2.066E+03, 2.960E+03, 3.967E+03, 5.066E+03, 6.237E+03])

fu = np.array([
    0.0, 0.0, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042,
    1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042,
    1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042,
    1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042,
    1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042,
    1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042, 1.042])

mask = rate > 0
Tfit = T[mask]
y = np.log(rate[mask])
sigma = np.log(fu[mask])  # temperature-dependent uncertainty in log-space

# fit function 
def model(T, p1, p2, p3, p4, p5, p6, p7):
    return (p1
            + p2/T
            + p3/T**(1/3)
            + p4*T**(1/3)
            + p5*T
            + p6*T**(5/3)
            + p7*np.log(T))

# perform fit
params, cov = curve_fit(model, Tfit, y, sigma=sigma, absolute_sigma=True, p0=np.zeros(7))

# compute residuals
lnRfit = model(Tfit, *params)
Rfit = np.exp(lnRfit)
resnorm = (y - lnRfit) / sigma

# chi-squared
chi2 = np.sum(resnorm**2)
ndof = len(y) - len(params)
chi2_red = chi2 / ndof
print(f"Chi^2 = {chi2:.2f}, Reduced Chi^2 = {chi2_red:.2f}")


# plot everything
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8,6), gridspec_kw={'height_ratios':[3,1]},sharex=True)

# top: data with temperature-dependent error bars + fit
ax1.errorbar(Tfit, np.exp(y), yerr=np.exp(y)*(fu[mask]-1), fmt='o', capsize=3, label='Rate')
T_plot = np.logspace(np.log10(Tfit.min()), np.log10(Tfit.max()), 300)
ax1.loglog(T_plot, np.exp(model(T_plot, *params)), '-', label='Least squares')
ax1.set_ylabel('reaction rate')
ax1.legend()

# display equation on plot
eqn = (
    r"$\ln R(T) = $"
    f"\n{params[0]:.3e}"
    f"\n+ {params[1]:.3e}/T"
    f"\n+ {params[2]:.3e}/T^{{1/3}}"
    f"\n+ {params[3]:.3e} T^{{1/3}}"
    f"\n+ {params[4]:.3e} T"
    f"\n+ {params[5]:.3e} T^{{5/3}}"
    f"\n+ {params[6]:.3e} ln T"
)
ax1.text(0.7, 0.05, eqn, transform=ax1.transAxes, fontsize=10,
         verticalalignment='bottom', bbox=dict(boxstyle="round", alpha=0.7))

# bottom: normed resids
ax2.axhline(0, color='k', linestyle='--')
ax2.plot(Tfit, resnorm, color='blue')
ax2.set_xscale('log')
ax2.set_xlabel('T (GK)')
ax2.set_ylabel('normalized residuals')

ax2.text(0.15, 0.15, r'$(\ln R - \ln R_\mathrm{fit}) / \sigma$', transform=ax2.transAxes, fontsize=10,
         verticalalignment='bottom', bbox=dict(boxstyle="round", alpha=0.7))
#ax2.set_ylabel(r'$(\ln R - \ln R_\mathrm{fit}) / \sigma$')

plt.tight_layout()
plt.show()
