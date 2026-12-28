import seaborn as sns
from scipy import stats

def regplot(data=None, **kwargs):
    x, y = kwargs['x'], kwargs['y']
    res = stats.linregress(data[x], data[y])
    r2 = res.rvalue**2
    sns.regplot(data, x=x, y=y, **kwargs)
    return r2