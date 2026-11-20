"""Validate the official IXI T1 tar and index complete subjects without overwrites."""
import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import re
import tarfile

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'data'
ARCHIVE = ROOT/'cache/ixi/IXI-T1.tar'
RAW = ROOT/'raw/IXI/T1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first', type=int, help='Index only this many already-downloaded members for development.')
    args = parser.parse_args()
    if args.first is not None and args.first < 1:
        parser.error('--first must be positive')
    RAW.mkdir(parents=True, exist_ok=True)
    archive_path = ARCHIVE if ARCHIVE.exists() or not args.first else ARCHIVE.with_suffix('.tar.part')
    if not args.first and archive_path.stat().st_size != 4840816640:
        raise ValueError('Archive length differs from the recorded official release')
    rows = []
    seen = set()
    with tarfile.open(archive_path, 'r:') as archive:
        for member in archive:
            if not member.isfile():
                continue
            match = re.fullmatch(r'(IXI\d+)-([A-Za-z]+)-\d+-T1\.nii\.gz', member.name)
            if not match or member.name in seen:
                raise ValueError(f'Unexpected or duplicate file: {member.name}')
            seen.add(member.name)
            packed = archive.extractfile(member).read()
            if len(packed) != member.size:
                raise ValueError(f'Truncated: {member.name}')
            payload = gzip.decompress(packed)
            header = nib.Nifti1Header.from_fileobj(io.BytesIO(payload), check=True)
            shape = header.get_data_shape()
            zooms = header.get_zooms()
            if len(shape) != 3 or min(shape) <= 0 or not np.all(np.isfinite(zooms)) or min(zooms) <= 0:
                raise ValueError(f'Invalid grid: {member.name}')
            if len(payload) < header.get_data_offset() + np.prod(shape)*header.get_data_dtype().itemsize:
                raise ValueError(f'Incomplete voxel payload: {member.name}')
            destination = RAW/member.name
            if destination.exists():
                if destination.read_bytes() != packed:
                    raise ValueError(f'Existing original differs: {destination}')
            else:
                temporary = destination.with_suffix('.gz.part')
                temporary.write_bytes(packed)
                temporary.replace(destination)
            subject, site = match.groups()
            rows.append([subject, site, str(destination.relative_to(ROOT)), *shape, *zooms,
                         hashlib.sha256(packed).hexdigest(), 'development_seen' if subject in ('IXI002','IXI012') else 'unassigned'])
            if len(rows) == args.first:
                break
    if not rows:
        raise ValueError('No T1 volumes')
    if args.first and len(rows) != args.first:
        raise ValueError('Fewer complete volumes than requested')
    index = ROOT/'processed/IXI'/('t1_inventory.csv' if not args.first else f't1_first_{args.first}.csv')
    index.parent.mkdir(parents=True, exist_ok=True)
    temp = index.with_suffix('.csv.part')
    with temp.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['subject','site','path_relative_to_data','nx','ny','nz','sx_mm','sy_mm','sz_mm','sha256','usage'])
        writer.writerows(sorted(rows))
    temp.replace(index)
    print(f'Indexed {len(rows)} T1 volumes from {len({row[0] for row in rows})} subjects.', flush=True)


if __name__ == '__main__':
    main()
