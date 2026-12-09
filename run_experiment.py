import argparse, csv, io, os, random, zipfile
from pathlib import Path
import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
import matplotlib
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.matplotlib'))
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pystoi import stoi
from pesq import pesq

ROOT = Path(__file__).resolve().parent
FS, N, H = 16000, 256, 128
WIN = np.sqrt(sig.windows.hann(N, sym=False))
torch.manual_seed(42); np.random.seed(42); random.seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))

def load(z, name):
    audio, fs = sf.read(io.BytesIO(z.read(name)), dtype='float32')
    if audio.ndim != 1: audio = audio.mean(axis=1)
    if fs != FS: audio = sig.resample_poly(audio, FS, fs)
    return audio

def stft(x):
    return sig.stft(x, FS, window=WIN, nperseg=N, noverlap=N-H, nfft=N, boundary='zeros', padded=True)[2] * WIN.sum()

def inverse(z, n):
    x = sig.istft(z / WIN.sum(), FS, window=WIN, nperseg=N, noverlap=N-H, nfft=N, input_onesided=True, boundary=True)[1]
    return np.pad(x, (0, max(0, n-len(x))))[:n]

def wiener(z):
    p = abs(z)**2
    noise = p[:, :min(10, p.shape[1])].mean(axis=1)
    out = np.zeros_like(p); prev = p[:, 0].copy()
    for i in range(p.shape[1]):
        if i:
            mask = p[:, i] / (noise + 1e-8) < 2
            noise[mask] = .9 * noise[mask] + .1 * p[mask, i]
        xi = .98 * prev / (noise + 1e-8) + .02 * np.maximum(p[:, i] / (noise + 1e-8) - 1, 0)
        out[:, i] = xi / (1 + xi)
        prev = out[:, i]**2 * p[:, i]
    return out, noise

class Model(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.fc = nn.Linear(dim, 64); self.gru = nn.GRU(64, 64, batch_first=True); self.out = nn.Linear(64, 129)
    def forward(self, x):
        return self.out(self.gru(torch.relu(self.fc(x)))[0])

def sisdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    target = (est @ ref) / (ref @ ref + 1e-8) * ref
    return 10*np.log10((target @ target + 1e-12) / ((est-target) @ (est-target) + 1e-8))

def main():
    parser = argparse.ArgumentParser(description='Train and evaluate the speech enhancement models.')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data', help='Directory containing the four dataset ZIP files')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results', help='Directory to write results')
    args = parser.parse_args()
    output = args.output_dir; output.mkdir(parents=True, exist_ok=True)
    paths = [args.data_dir/'noisy_trainset_28spk_wav.zip', args.data_dir/'clean_trainset_28spk_wav.zip', args.data_dir/'noisy_testset_wav.zip', args.data_dir/'clean_testset_wav.zip']
    with zipfile.ZipFile(paths[0]) as nt, zipfile.ZipFile(paths[1]) as ct, zipfile.ZipFile(paths[2]) as ne, zipfile.ZipFile(paths[3]) as ce:
        train = sorted(n for n in nt.namelist() if n.lower().endswith('.wav'))[:400]
        tests = sorted(n for n in ne.namelist() if n.lower().endswith('.wav'))
        clean_train = {Path(n).name:n for n in ct.namelist() if n.lower().endswith('.wav')}
        clean_test = {Path(n).name:n for n in ce.namelist() if n.lower().endswith('.wav')}
        features=[]
        print(f'Preparing {len(train)} training files', flush=True)
        for k, name in enumerate(train):
            y=load(nt,name); x=load(ct,clean_train[Path(name).name]); n=min(len(x),len(y)); Y=stft(y[:n]); X=stft(x[:n]); gain,_=wiener(Y)
            mag=np.log1p(abs(Y)); irm=np.minimum(abs(X)/(abs(Y)+1e-8),1.5)
            features.append((torch.from_numpy(np.concatenate((mag,gain)).T.copy()).float(),torch.from_numpy(irm.T.copy()).float()))
            if (k+1)%100==0: print('Prepared',k+1,flush=True)
        models=[Model(129),Model(258)]
        for idx,model in enumerate(models):
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            for epoch in range(15):
                order=torch.randperm(len(features)).tolist(); losses=[]
                for start in range(0,len(order),16):
                    batch=[features[i] for i in order[start:start+16]]
                    xx=pad_sequence([v[0][:,:129] if idx==0 else v[0] for v in batch],batch_first=True)
                    yy=pad_sequence([v[1] if idx==0 else v[1]-v[0][:,129:] for v in batch],batch_first=True)
                    mask=pad_sequence([torch.ones(len(v[0])) for v in batch],batch_first=True).unsqueeze(-1)
                    pred=model(xx); loss=(((pred-yy)**2)*mask).sum()/(mask.sum()*129)
                    opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
                print(f'Model {idx+1} epoch {epoch+1}/15 loss {np.mean(losses):.6f}',flush=True)
            torch.save(model.state_dict(),output/('ablation.pt' if idx==0 else 'proposed.pt'))
            model.eval()
        methods=['Noisy','Wiener','Spectral subtraction','Ablated','Proposed']
        scores=[]
        print(f'Evaluating {len(tests)} test files',flush=True)
        with torch.no_grad():
            for i,name in enumerate(tests):
                y=load(ne,name); x=load(ce,clean_test[Path(name).name]); n=min(len(y),len(x)); x=x[:n]; y=y[:n]
                Y=stft(y); gain,noise=wiener(Y); mag=np.log1p(abs(Y))
                a=models[0](torch.tensor(mag.T[None],dtype=torch.float32)).numpy()[0].T
                p=models[1](torch.tensor(np.concatenate((mag,gain)).T[None],dtype=torch.float32)).numpy()[0].T
                ss=np.maximum(1-np.sqrt(noise[:,None]/(abs(Y)**2+1e-8)),.05)
                candidates=[y,inverse(gain*Y,n),inverse(ss*Y,n),inverse(np.maximum(a,0)*Y,n),inverse(np.maximum(gain+p,0)*Y,n)]
                for method,c in zip(methods,candidates):
                    try: pq=pesq(FS,x.astype('float32'),c.astype('float32'),'wb')
                    except Exception as e: print('PESQ error',name,method,e,flush=True); pq=float('nan')
                    scores.append([Path(name).name,method,pq,stoi(x,c,FS,extended=False),sisdr(x,c)])
                if i<5:
                    sf.write(output/('noisy_'+Path(name).name),y,FS); sf.write(output/('enhanced_'+Path(name).name),candidates[-1],FS)
                if (i+1)%50==0: print('Evaluated',i+1,flush=True)
    with (output/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['file','method','pesq','stoi','si_sdr_db']); w.writerows(scores)
    means=np.array([[np.nanmean([r[j] for r in scores if r[1]==m]) for j in range(2,5)] for m in methods])
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['method','PESQ','STOI','SI-SDR dB']); w.writerows([[m,*v] for m,v in zip(methods,means)])
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for j,(ax,title) in enumerate(zip(axes,['PESQ','STOI','SI-SDR (dB)'])):
        ax.bar(methods,means[:,j],color=['#7a8793','#5883ad','#65a99c','#e3ac54','#bc665b']); ax.set_title(title); ax.tick_params(axis='x',rotation=35); ax.grid(axis='y',alpha=.3)
    fig.suptitle('Speech enhancement on VoiceBank+DEMAND test set'); fig.savefig(output/'Fig2_Results.png',dpi=300)
    print('Results saved to',output,flush=True)

if __name__=='__main__': main()
