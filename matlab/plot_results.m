function plot_results(scoresPath,outputDir)
%PLOT_RESULTS Recreate Figures 2–5 from a per-recording scores CSV.
% Example: plot_results('../results/scores.csv','../matlab_figures')
if nargin<1, scoresPath=fullfile(fileparts(mfilename('fullpath')),'..','results','scores.csv'); end
if nargin<2, outputDir=fullfile(fileparts(mfilename('fullpath')),'..','matlab_figures'); end
if ~exist(outputDir,'dir'), mkdir(outputDir); end
data=readtable(scoresPath,TextType='string');
methods={'Noisy','Wiener','Spectral subtraction','Ablated','Proposed'};
short={'Noisy','Wiener','Spec. sub.','Ablated','Proposed'};
fields={'pesq','stoi','si_sdr_db'}; titles={'PESQ','STOI','SI-SDR (dB)'};
files=unique(data.file,'stable'); N=numel(files); values=nan(N,5,3);
for m=1:5
    subset=data(data.method==methods{m},:);
    assert(height(subset)==N,'Each method must have one row per recording.');
    assert(numel(unique(subset.file))==N,'Duplicate recording rows for %s.',methods{m});
    [found,idx]=ismember(files,subset.file);
    assert(all(found),'Missing recording rows for %s.',methods{m});
    for j=1:3, values(:,m,j)=subset.(fields{j})(idx); end
end
colors=[0.48 0.53 0.58;0.31 0.50 0.66;0.35 0.65 0.58;0.88 0.66 0.28;0.74 0.38 0.35];
fig=figure(Color='w',Position=[100 100 1350 450]);
for j=1:3
    subplot(1,3,j); means=mean(values(:,:,j),1,'omitnan');
    b=bar(means,FaceColor='flat'); b.CData=colors;
    xticks(1:5); xticklabels(short); xtickangle(35); title(titles{j}); grid on;
end
sgtitle(sprintf('Speech enhancement on %d VoiceBank+DEMAND test recordings',N));
exportgraphics(fig,fullfile(outputDir,'Fig2_Results.png'),Resolution=300);

fig=figure(Color='w',Position=[100 100 1350 500]);
for j=1:3
    subplot(1,3,j); hold on;
    for m=1:5
        v=values(:,m,j); v=v(isfinite(v));
        if ~isempty(v), boxchart(m*ones(size(v)),v,BoxFaceColor=colors(m,:),MarkerStyle='none'); end
    end
    xticks(1:5); xticklabels(short); xtickangle(35); title(titles{j}); grid on;
end
sgtitle(sprintf('Score distributions across %d recordings (outliers hidden)',N));
exportgraphics(fig,fullfile(outputDir,'Fig3_Score_Distributions.png'),Resolution=300);

fig=figure(Color='w',Position=[100 100 1350 500]);
for j=1:3
    subplot(1,3,j); hold on;
    for m=2:5
        v=values(:,m,j)-values(:,1,j); v=v(isfinite(v));
        if ~isempty(v), boxchart((m-1)*ones(size(v)),v,BoxFaceColor=colors(m,:),MarkerStyle='none'); end
    end
    yline(0,'k-'); xticks(1:4); xticklabels(short(2:5)); xtickangle(35);
    title(['Change in ' titles{j}]); grid on;
end
sgtitle('Per-recording change relative to noisy input (outliers hidden)');
exportgraphics(fig,fullfile(outputDir,'Fig4_Change_From_Noisy.png'),Resolution=300);

fig=figure(Color='w',Position=[100 100 1350 500]);
for j=1:3
    subplot(1,3,j); rate=nan(1,4);
    for m=2:5
        a=values(:,m,j); b=values(:,1,j); valid=isfinite(a)&isfinite(b);
        if any(valid), rate(m-1)=100*mean(a(valid)>b(valid)); end
    end
    b=bar(rate,FaceColor='flat'); b.CData=colors(2:5,:);
    xticks(1:4); xticklabels(short(2:5)); xtickangle(35); ylim([0 110]);
    ylabel('Recordings improved (%)'); title(titles{j}); grid on;
    for m=1:4
        if isfinite(rate(m)), text(m,rate(m)+2,sprintf('%.1f%%',rate(m)),HorizontalAlignment='center'); end
    end
end
sgtitle('Strict improvement over noisy input (ties excluded)');
exportgraphics(fig,fullfile(outputDir,'Fig5_Improvement_Rate.png'),Resolution=300);
fprintf('Saved figures to %s\n',outputDir);
end
