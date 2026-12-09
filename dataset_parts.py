"""Split and restore the original ZIPs without extracting audio files."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = ['clean_trainset_28spk_wav.zip', 'noisy_trainset_28spk_wav.zip',
         'clean_testset_wav.zip', 'noisy_testset_wav.zip']
CHUNK_SIZE = 1024 * 1024 * 1024

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['split', 'restore'])
    parser.add_argument('--source', type=Path, default=Path('D:/DOWNLOADS'))
    args = parser.parse_args()
    data_dir = ROOT / 'data'
    data_dir.mkdir(exist_ok=True)
    for name in NAMES:
        if args.action == 'split':
            source = args.source / name
            if list(data_dir.glob(name + '.part*')):
                raise FileExistsError(f'Parts already exist for {name}; refusing to overwrite')
            digest = hashlib.sha256()
            with source.open('rb') as original:
                index = 1
                while original.tell() < source.stat().st_size:
                    part = data_dir / f'{name}.part{index:03d}'
                    remaining = CHUNK_SIZE
                    with part.open('xb') as out:
                        while remaining:
                            chunk = original.read(min(remaining, 8 * 1024 * 1024))
                            if not chunk: break
                            digest.update(chunk); out.write(chunk); remaining -= len(chunk)
                    print(f'Wrote {part.name}', flush=True)
                    index += 1
            with (data_dir / (name + '.sha256')).open('x', encoding='ascii') as out:
                out.write(digest.hexdigest() + '\n')
        else:
            parts = sorted(data_dir.glob(name + '.part*'))
            expected = (data_dir / (name + '.sha256')).read_text(encoding='ascii').strip()
            if not parts: raise FileNotFoundError(f'No parts found for {name}; run git lfs pull')
            target = data_dir / name
            digest = hashlib.sha256()
            with target.open('xb') as out:
                for part in parts:
                    with part.open('rb') as inp:
                        while data := inp.read(8 * 1024 * 1024):
                            digest.update(data); out.write(data)
            if digest.hexdigest() != expected:
                raise ValueError(f'Checksum mismatch for {name}; reconstructed file retained for inspection')
            print(f'Restored and verified {name}', flush=True)

if __name__ == '__main__': main()
