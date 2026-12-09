"""Alternate GPU selection for the frozen decoder protocol (called under its run lock)."""
import csv
import os
import subprocess
import time

import rdn_decoder_x2


def query(kind, fields):
    data = subprocess.check_output(
        ['nvidia-smi', '--query-'+kind+'='+fields, '--format=csv,noheader,nounits'], text=True)
    return list(csv.reader(data.splitlines(), skipinitialspace=True))


def wait_selected_gpu():
    target = os.environ['MRI_GPU'].strip().casefold()
    if not target:
        raise ValueError('MRI_GPU must specify a model substring, GPU index or UUID')
    while True:
        devices = query('gpu', 'index,uuid,name,memory.free,utilization.gpu')
        matches = [r for r in devices if target in (r[0], r[1].casefold())
                   or (not target.isdigit() and target in r[2].casefold())]
        if not matches:
            raise ValueError(f'GPU selector matched no device: {target}')
        busy = {r[0] for r in query('compute-apps', 'gpu_uuid') if r}
        for index, uuid, name, free, util in matches:
            if uuid not in busy and int(free) >= 22000 and int(util) <= 5:
                os.environ['CUDA_VISIBLE_DEVICES'] = uuid
                print('Selected idle GPU', index, name, uuid, flush=True)
                return
        time.sleep(60)


if __name__ == '__main__':
    # Keep the hashed experiment and sampling sources usable with existing manifests.
    rdn_decoder_x2.wait_gpu = wait_selected_gpu
    rdn_decoder_x2.main()
