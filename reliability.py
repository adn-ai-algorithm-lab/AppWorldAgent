"""Beta-binomial task reliability; Python standard library only."""
import argparse
import json
import math
from pathlib import Path


def _cf(a, b, x):
    tiny, eps = 1e-300, 3e-14
    c = 1.0
    d = 1 - (a+b)*x/(a+1)
    if abs(d) < tiny: d = tiny
    d = 1/d
    h = d
    for m in range(1, 10001):
        aa = m*(b-m)*x/((a+2*m-1)*(a+2*m))
        d = 1+aa*d
        if abs(d) < tiny: d = tiny
        c = 1+aa/c
        if abs(c) < tiny: c = tiny
        d = 1/d
        h *= d*c
        aa = -(a+m)*(a+b+m)*x/((a+2*m)*(a+2*m+1))
        d = 1+aa*d
        if abs(d) < tiny: d = tiny
        c = 1+aa/c
        if abs(c) < tiny: c = tiny
        d = 1/d
        delta = d*c
        h *= delta
        if abs(delta-1) < eps: return h
    raise ArithmeticError('Incomplete beta did not converge')


def beta_cdf(x, a, b):
    if not all(math.isfinite(v) for v in (x,a,b)) or a <= 0 or b <= 0 or not 0 <= x <= 1:
        raise ValueError('Require 0 <= x <= 1 and finite positive beta shapes')
    if x == 0: return 0.0
    if x == 1: return 1.0
    front = math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log1p(-x))
    value = front*_cf(a,b,x)/a if x < (a+1)/(a+b+2) else 1-front*_cf(b,a,1-x)/b
    return max(0.0,min(1.0,value))


def posterior(k, n, threshold=0.95, prior='uniform'):
    if isinstance(k,bool) or isinstance(n,bool) or not isinstance(k,int) or not isinstance(n,int) or not 0 <= k <= n:
        raise ValueError('Require integer counts 0 <= k <= n')
    if prior not in ('uniform','jeffreys'): raise ValueError('Unknown prior')
    a0 = b0 = 1.0 if prior == 'uniform' else 0.5
    a,b = k+a0,n-k+b0
    return {'successes':k,'trials':n,'failures':n-k,'threshold':threshold,
            'prior':{'name':prior,'a':a0,'b':b0},'posterior':{'a':a,'b':b},
            'posterior_mean':a/(a+b),'p_alpha_below_threshold':beta_cdf(threshold,a,b)}


def task_estimates(rows, threshold=0.95, prior='uniform'):
    graded = [r for r in rows if r.get('status')=='graded' and isinstance(r.get('task_success'),bool)]
    errors = [r for r in rows if r.get('status') in {
        'model_error','harness_error','worker_timeout','worker_crashed','worker_exit_error','interrupted'}]
    k = sum(r['task_success'] for r in graded)
    return {'conditional_on_graded':posterior(k,len(graded),threshold,prior),
            'end_to_end_recorded':posterior(k,len(graded)+len(errors),threshold,prior),
            'ungraded_errors':len(errors),'excluded_records':len(rows)-len(graded)-len(errors),
            'assumptions':'Independent Bernoulli trials for one fixed task/model/harness configuration. Missing and check-only trials are excluded; end-to-end counts terminal errors as unsuccessful.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--successes',type=int)
    parser.add_argument('--trials',type=int)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--threshold',type=float,default=0.95)
    parser.add_argument('--prior',choices=['uniform','jeffreys'],default='uniform')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.run_dir:
        if args.successes is not None or args.trials is not None:parser.error('Use counts or --run-dir, not both')
        root=args.run_dir.resolve();manifest=json.loads((root/'manifest.json').read_text())
        by_task={}
        for job in manifest['jobs']:
            original=Path(job['trial_directory'])/'result.json'
            # Portable bundles may have been moved since their creation.
            portable=root/'trials'/job['task_id']/f'r{job["repetition"]:02}'/'result.json'
            path=portable if portable.exists() else original
            if path.exists():by_task.setdefault(job['task_id'],[]).append(json.loads(path.read_text()))
        result={'threshold':args.threshold,'prior':args.prior,'tasks':{}}
        for tid,rows in by_task.items():
            policies={(r.get('runner_revision','legacy'),r.get('max_no_tool_recoveries',0)) for r in rows}
            if len(policies)>1:parser.error(f'{tid}: mixed harness revisions/policies; analyze separate runs')
            result['tasks'][tid]=task_estimates(rows,args.threshold,args.prior)
        result['notes']=['Do not pool old and patched harness trials. Estimates concern recorded trials, not missing scheduled trials.',
                         'Posterior probability is model- and prior-dependent; it is not token confidence or proof of deterministic correctness.']
    else:
        if args.successes is None or args.trials is None:parser.error('Provide --successes and --trials, or --run-dir')
        result=posterior(args.successes,args.trials,args.threshold,args.prior)
    text=json.dumps(result,indent=2)
    if args.output:args.output.write_text(text+'\n')
    print(text)


if __name__=='__main__':main()
