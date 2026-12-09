function run_speech_enhancement(dataDir, outputDir)
%RUN_SPEECH_ENHANCEMENT Train and evaluate the speech-enhancement models.
% Requires R2024a+, Deep Learning Toolbox, Signal Processing Toolbox and
% Audio Toolbox. PESQ optionally uses the Python pesq package via pyenv.
% Dataset folders must be extracted; see matlab/README.md.

if nargin < 1, dataDir = fullfile(fileparts(mfilename('fullpath')), '..', 'VoiceBank_DEMAND'); end
if nargin < 2, outputDir = fullfile(fileparts(mfilename('fullpath')), '..', 'matlab_results'); end
if ~exist(outputDir, 'dir'), mkdir(outputDir); end
assert(exist('trainnet', 'file') ~= 0, 'trainnet requires a recent Deep Learning Toolbox.');
assert(exist('stoi', 'file') ~= 0, 'stoi requires Audio Toolbox R2024a or later.');
rng(42, 'twister');
fs = 16000; nfft = 256; hop = 128;
win = sqrt(hann(nfft, 'periodic'));
names = {'Noisy','Wiener','Spectral subtraction','Ablated','Proposed'};
noisyTrain = fullfile(dataDir, 'noisy_trainset_28spk_wav');
cleanTrain = fullfile(dataDir, 'clean_trainset_28spk_wav');
noisyTest = fullfile(dataDir, 'noisy_testset_wav');
cleanTest = fullfile(dataDir, 'clean_testset_wav');
trainFiles = dir(fullfile(noisyTrain, '*.wav'));
testFiles = dir(fullfile(noisyTest, '*.wav'));
assert(~isempty(trainFiles) && ~isempty(testFiles), 'Dataset WAV folders missing: see matlab/README.md.');
[~, ix] = sort({trainFiles.name}); trainFiles = trainFiles(ix);
[~, ix] = sort({testFiles.name}); testFiles = testFiles(ix);
trainFiles = trainFiles(1:min(400, numel(trainFiles)));
X = cell(numel(trainFiles), 1); T = X;
fprintf('Preparing %d training recordings...\n', numel(trainFiles));
for i = 1:numel(trainFiles)
    [y,x] = readPair(noisyTrain, cleanTrain, trainFiles(i).name, fs);
    Y = analysisSTFT(y, win, hop); S = analysisSTFT(x, win, hop);
    [g,~] = wienerGain(Y);
    X{i} = single([log1p(abs(Y));g]);
    T{i} = single(min(abs(S)./(abs(Y)+1e-8),1.5));
    if mod(i,100)==0, fprintf('Prepared %d\n',i); end
end
options = trainingOptions('adam', MaxEpochs=15, MiniBatchSize=16, ...
    InitialLearnRate=1e-3, Shuffle='every-epoch', Verbose=true, ...
    InputDataFormats='CT', TargetDataFormats='CT', ExecutionEnvironment='cpu');
ablX = cellfun(@(v) v(1:129,:), X, UniformOutput=false);
residual = cellfun(@(t,v) t-v(130:end,:), T, X, UniformOutput=false);
fprintf('Training ablated GRU...\n');
abl = trainnet(ablX,T,makeLayers(129),'mse',options);
fprintf('Training Wiener-guided GRU...\n');
prop = trainnet(X,residual,makeLayers(258),'mse',options);
save(fullfile(outputDir,'matlab_models.mat'),'abl','prop','-v7.3');

canPesq = false;
try
    py.importlib.import_module('pesq');
    canPesq = true;
catch
    warning('PESQ unavailable: configure pyenv with the Python pesq package. PESQ will be NaN.');
end
n = numel(testFiles); metrics = nan(n,5,3);
fprintf('Evaluating %d test recordings...\n',n);
for i = 1:n
    [y,x] = readPair(noisyTest,cleanTest,testFiles(i).name,fs);
    Y = analysisSTFT(y,win,hop); [g,noise] = wienerGain(Y);
    mag = log1p(abs(Y));
    maskA = extractdata(predict(abl,dlarray(single(mag),'CT')));
    delta = extractdata(predict(prop,dlarray(single([mag;g]),'CT')));
    maskS = max(1-sqrt(noise./(abs(Y).^2+1e-8)),0.05);
    candidates = {y, synthesisSTFT(g.*Y,win,hop,numel(y)), ...
        synthesisSTFT(maskS.*Y,win,hop,numel(y)), ...
        synthesisSTFT(max(double(maskA),0).*Y,win,hop,numel(y)), ...
        synthesisSTFT(max(g+double(delta),0).*Y,win,hop,numel(y))};
    for m = 1:5
        z = candidates{m};
        if canPesq
            try
                metrics(i,m,1) = double(py.pesq.pesq(int32(fs),py.numpy.array(x'),py.numpy.array(z'),'wb'));
            catch err
                warning('PESQ failed for %s / %s: %s',testFiles(i).name,names{m},err.message);
            end
        end
        metrics(i,m,2) = stoi(z,x,fs);
        metrics(i,m,3) = sisdr(x,z);
    end
    if i<=5
        audiowrite(fullfile(outputDir,['noisy_' testFiles(i).name]),y,fs);
        audiowrite(fullfile(outputDir,['enhanced_' testFiles(i).name]),candidates{5},fs);
    end
    if mod(i,50)==0, fprintf('Evaluated %d/%d\n',i,n); end
end
file = strings(n*5,1); method = file; pesq = zeros(n*5,1); stoiScore=pesq; si_sdr_db=pesq;
for i=1:n
    for m=1:5
        row=(i-1)*5+m; file(row)=string(testFiles(i).name); method(row)=names{m};
        pesq(row)=metrics(i,m,1); stoiScore(row)=metrics(i,m,2); si_sdr_db(row)=metrics(i,m,3);
    end
end
scores = table(file,method,pesq,stoiScore,si_sdr_db,VariableNames={'file','method','pesq','stoi','si_sdr_db'});
writetable(scores,fullfile(outputDir,'scores.csv'));
averages = squeeze(mean(metrics,1,'omitnan'));
summary = table(string(names(:)),averages(:,1),averages(:,2),averages(:,3), ...
    VariableNames={'method','PESQ','STOI','SI_SDR_dB'});
writetable(summary,fullfile(outputDir,'summary.csv')); disp(summary);
plot_results(fullfile(outputDir,'scores.csv'),outputDir);
end

function layers=makeLayers(inputSize)
layers = [sequenceInputLayer(inputSize,Normalization='none')
    fullyConnectedLayer(64)
    reluLayer
    gruLayer(64,OutputMode='sequence')
    fullyConnectedLayer(129)];
end

function [y,x]=readPair(noisyDir,cleanDir,name,fs)
[y,fy]=audioread(fullfile(noisyDir,name)); [x,fx]=audioread(fullfile(cleanDir,name));
y=mean(y,2); x=mean(x,2);
if fy~=fs, y=resample(y,fs,fy); end
if fx~=fs, x=resample(x,fs,fx); end
n=min(numel(x),numel(y)); x=x(1:n); y=y(1:n);
end

function Z=analysisSTFT(x,w,hop)
% Zero padding and complete frames match the Python experiment's geometry.
N=numel(w); x=[zeros(N/2,1);x(:);zeros(N/2,1)];
remainder=mod(numel(x)-N,hop);
if remainder~=0, x=[x;zeros(hop-remainder,1)]; end
count=1+(numel(x)-N)/hop; Z=complex(zeros(N/2+1,count));
for k=1:count
    start=(k-1)*hop+1; z=fft(x(start:start+N-1).*w); Z(:,k)=z(1:N/2+1);
end
end

function x=synthesisSTFT(Z,w,hop,n)
N=numel(w); count=size(Z,2); x=zeros((count-1)*hop+N,1); norm=zeros(size(x));
for k=1:count
    spectrum=[Z(:,k);conj(Z(end-1:-1:2,k))]; frame=real(ifft(spectrum));
    idx=(k-1)*hop+(1:N); x(idx)=x(idx)+frame.*w; norm(idx)=norm(idx)+w.^2;
end
valid=norm>1e-12; x(valid)=x(valid)./norm(valid); x=x(N/2+1:end-N/2);
if numel(x)<n, x(end+1:n)=0; end
x=x(1:n);
end

function [gain,noise]=wienerGain(Y)
p=abs(Y).^2; noise=mean(p(:,1:min(10,size(p,2))),2); gain=zeros(size(p)); prev=p(:,1);
for k=1:size(p,2)
    if k>1
        mask=p(:,k)./(noise+1e-8)<2;
        noise(mask)=0.9*noise(mask)+0.1*p(mask,k);
    end
    xi=0.98*prev./(noise+1e-8)+0.02*max(p(:,k)./(noise+1e-8)-1,0);
    gain(:,k)=xi./(1+xi); prev=gain(:,k).^2.*p(:,k);
end
end

function value=sisdr(ref,est)
ref=ref-mean(ref); est=est-mean(est); target=(est'*ref)/(ref'*ref+1e-8)*ref;
err=est-target; value=10*log10((target'*target+1e-12)/(err'*err+1e-8));
end
