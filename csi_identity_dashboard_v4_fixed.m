clc;
clear;
close all;

%% =========================================================
%   AI WIFI CSI SECURITY DASHBOARD  -  PERSON IDENTIFICATION  (v2)
%   ESP32-S3 (COM6, 115200) | known people | stranger alarm
%
%   Serial format (verified against rx_esp32s3.c):   CSI,a0,a1,...,a63
%       a_i = round(sqrt(re^2+im^2)), re/im are int8  ->  integer 0..181.
%       The firmware ALWAYS prints 64 values (zero-padded if the CSI buffer was
%       shorter). 'STAT,key=value,...' lines are firmware statistics, not CSI.
%   Before calibration a CSI DATA VALIDATION (debug) stage shows the first
%   packets and asks whether to start calibration (cfg.debugMode).
%
%   Filters (from csi_visualizer.m): null-subcarrier mask, moving-baseline removal
%   (EMA) -> delta -> smoothed motion index, motion threshold calibrated from the
%   EMPTY recordings (mean + 4*std). Used as EXTRA features + the live motion graph.
%   Calibration: every phase starts when you press ENTER (R = redo previous phase, ESC = cancel).
%
%   Stage 1: EMPTY / STATIC / MOVING     (presence model)
%   Stage 2: WHO is it?  (identity RF + per-person distance gate)
%   Stage 3: decision logic (debounced, confirmed, revocable)
%
%   NOTE: all numbers shown are MODEL SCORES (Random-Forest vote shares),
%   not calibrated probabilities. Accuracy figures are computed on a
%   round that was never used for training or for threshold selection.
% ==========================================================

%% ---------------- SETTINGS ----------------
cfg.port        = "COM6";
cfg.baud        = 115200;

% >>> the registered people (2 or more) <<<
cfg.people      = {'AHMED','MOHAMED'};

cfg.windowSize  = 100;     % frames per window (~4 s at ~25 frames/s)
cfg.stepSize    = 10;      % predict every N new frames
cfg.calStep     = 10;      % window step used when building training data
cfg.skipFirst   = 'auto';  % 'auto' = decided from the debug stage data; or force 0 / 2
cfg.skipFirstFallback = 2; % used by 'auto' ONLY when cfg.debugMode = false
cfg.firstZeroTol = 0.01;   % 'auto': skip the first 2 subcarriers if they are both 0 in >= this share of packets

% --- CSI data validation / debug stage (runs before calibration) ---
cfg.debugMode    = true;
cfg.debugPackets = 10;     % valid packets to collect
cfg.debugShow    = 10;     % rows shown in the table
cfg.debugTimeout = 30;     % seconds to wait for the packets

% --- calibration (>= 3 rounds: train / validation / test) ---
cfg.calRounds   = 4;       % rounds 1..R-2 train, R-1 sets the thresholds, R tests
cfg.calDuration = 25;      % seconds recorded per phase
cfg.emptyFactor = 2;       % EMPTY is recorded this many times longer (reference for thresholds / filters)
cfg.enterToStart = true;   % every phase waits for ENTER (or the START button); false = automatic
cfg.getReady    = 5;       % seconds after ENTER before recording starts (get into position)
cfg.getReadyEmpty = 12;    % same for the EMPTY phase (everybody must leave the room)
cfg.trimStartSec = 1.0;    % seconds thrown away at the start of every recording (settling)
cfg.trimEndSec  = 0.5;     % ... and at its end
cfg.positions   = {'CENTER of the TX-RX line','CLOSER to TX','CLOSER to RX','CENTER, a bit to the LEFT','CLOSER to RX, a bit to the RIGHT'};
cfg.moveStyles  = {'normal walk back and forth','slow walk','fast walk','diagonal path'};
% --- filters (taken from csi_visualizer.m) ---
cfg.flt.alpha   = 0.05;    % moving-baseline adaptation (EMA): 0.01 slower ... 0.1 faster
cfg.flt.warmup  = 30;      % frames used to settle the baseline (running mean at first)
cfg.flt.smooth  = 0.7;     % motion index smoothing: ms = 0.7*ms + 0.3*m
cfg.flt.minThr  = 0.8;     % lower bound of the calibrated motion threshold (amplitude units)
cfg.flt.thrK    = 4;       % threshold = mean + thrK*std of the motion index in the EMPTY recordings
cfg.strangerTest = false;  % true: after the rounds, record a 3rd person (NOT used for training)
cfg.nSel        = 8;       % subcarriers (std / diff) for the presence model
cfg.nIdSel      = 30;      % identity features kept (Fisher, training rounds only)
cfg.nTrees      = 150;
cfg.leaf        = 3;
cfg.calFile     = 'csi_identity_calibration.mat';
cfg.rawFile     = 'csi_identity_raw_recordings.mat';  % every recording is saved here BEFORE training (nothing is lost if training fails)
cfg.retrainFromRaw = false; % true: skip recording and retrain from cfg.rawFile (e.g. after a failed training)

% --- identity decision (see logicStep) ---
cfg.idWin         = 10;    % windows in the voting buffer
cfg.idMinWin      = 5;     % windows needed before any identity decision
cfg.knownFrac     = 0.5;   % >= this share of windows passing the "known" gate  -> known person
cfg.strangerFrac  = 0.25;  % <= this share passing the gate -> stranger (in between = still IDENTIFYING, no alarm)
cfg.minPersonShare= 0.55;  % winner's share among known windows (else keep IDENTIFYING)
cfg.knownConfirm  = 3;     % consecutive identical decisions to announce a person
cfg.switchConfirm = 6;     % ... to switch from one known person to another
cfg.strangerConfirm = 6;   % ... to announce STRANGER (alarm)
cfg.revokeConfirm = 6;     % ... to cancel an alarm because the person is known
cfg.enterConfirm  = 3;     % consecutive occupied windows = entry
cfg.exitConfirm   = 5;     % consecutive EMPTY windows = exit
cfg.distMargin    = 1.15;  % multiplies the per-person distance limit (bigger = fewer false alarms,
                           % more risk of accepting strangers)
cfg.thrPct        = 95;    % percentile of validation distances used as the limit

% --- alarm: PC sound only. Replace alarmFcn to drive real hardware later ---
cfg.beepPeriod  = 1.5;
cfg.alarmFcn    = @defaultAlarm;   % called with 'ON' | 'TICK' | 'OFF'

cfg.runSelfTest = false;   % true: run the decision-logic scenarios (no hardware) and exit

% signature of everything that changes the saved model
% (skipFirst is not part of it: its effect is stored inside the model as M.valid)
cfg.sig = struct('version',5,'windowSize',cfg.windowSize,'nSel',cfg.nSel, ...
                 'nIdSel',cfg.nIdSel);
cfg.sig.people = cfg.people;

if cfg.runSelfTest
    runParserSelfTest(cfg);
    runFilterSelfTest(cfg);
    runLogicSelfTest(cfg);
    return;
end

classNames = {'EMPTY','PERSON STATIC','PERSON MOVING'};
nP = numel(cfg.people);

%% ---------------- COLORS ----------------
BG     = [0.050 0.065 0.100];
PANEL  = [0.075 0.100 0.155];
CARD   = [0.095 0.130 0.195];
EDGE   = [0.15 0.30 0.42];
CYAN   = [0.10 0.85 1.00];
GREEN  = [0.20 1.00 0.55];
RED    = [1.00 0.30 0.20];
ORANGE = [1.00 0.65 0.10];
TXT2   = [0.65 0.75 0.85];
palette = [0.20 0.80 1.00; 0.80 0.45 1.00; 0.30 1.00 0.50; 1.00 0.90 0.20; 0.20 0.60 1.00];
cfg.personColor = palette(mod((1:nP)-1,size(palette,1))+1,:);
cfg.classColor = [GREEN; ORANGE; RED];
cfg.cyan = CYAN; cfg.green = GREEN; cfg.panel = PANEL;

%% ---------------- SERIAL ----------------
fprintf('\nConnecting to ESP32-S3 on %s ...\n', cfg.port);
s = serialport(cfg.port, cfg.baud);
configureTerminator(s,"LF");
s.Timeout = 2;
flushSerial(s);
fprintf('ESP32 connected.\n');

%% =========================================================
%        CSI DATA VALIDATION / DEBUG STAGE (before calibration)
% ==========================================================
D = [];  startChoice = '';
if cfg.debugMode
    while true
        D = csiDebugStage(s,cfg);
        if ~ishandle(D.fig)                       % window closed by the user
            try, delete(s); catch, end
            return;
        end
        if D.N > 0, break; end
        a = questdlg(['No valid CSI packet was received. See the window / Command Window ' ...
            'for the counters (STAT line, rejected lines).'],'CSI validation','Retry','Cancel','Retry');
        close(D.fig);
        if ~strcmp(a,'Retry')
            try, delete(s); catch, end
            return;
        end
    end
    startChoice = csiStartDialog(D,cfg);
    close(D.fig);
    if strcmp(startChoice,'Cancel')
        fprintf('\nStopped by the user after CSI validation.\n');
        try, delete(s); catch, end
        return;
    end
end
if ischar(cfg.skipFirst)                          % 'auto'
    if ~isempty(D), cfg.skipFirst = D.recommendedSkip;
    else,           cfg.skipFirst = cfg.skipFirstFallback; end
end
fprintf('First subcarriers skipped for training: %d\n',cfg.skipFirst);

%% =========================================================
%                         GUI
% ==========================================================
fig = figure('Name','AI Wi-Fi CSI Security System - Identity', ...
    'NumberTitle','off','Color',BG,'Position',[30 30 1500 900], ...
    'MenuBar','none','ToolBar','figure', ...
    'CloseRequestFcn',@(src,~) delete(src));
setappdata(fig,'recal',false);
setappdata(fig,'reset',false);

T = @(parent,str,pos,fg,bg,fs,fw,ha) uicontrol(parent,'Style','text', ...
    'Units','normalized','String',str,'Position',pos,'ForegroundColor',fg, ...
    'BackgroundColor',bg,'FontSize',fs,'FontWeight',fw,'HorizontalAlignment',ha);

%% ---- header ----
T(fig,'AI WIFI CSI SECURITY SYSTEM',[0.015 0.935 0.50 0.055],CYAN,BG,22,'bold','left');
T(fig,'WHO IS IT?  |  KNOWN PEOPLE vs STRANGER  |  RANDOM FOREST  |  ESP32-S3', ...
    [0.016 0.905 0.50 0.030],TXT2,BG,10,'normal','left');
statusTxt = T(fig,'ESP32 CONNECTED',[0.52 0.935 0.17 0.045],GREEN,BG,12,'bold','center');

btnRecal = uicontrol(fig,'Style','pushbutton','Units','normalized','String','RECALIBRATE', ...
    'Position',[0.71 0.940 0.13 0.045],'FontSize',10,'FontWeight','bold', ...
    'BackgroundColor',[0.10 0.35 0.50],'ForegroundColor','w', ...
    'Callback',@(~,~) setappdata(fig,'recal',true));
btnReset = uicontrol(fig,'Style','pushbutton','Units','normalized','String','RESET COUNTERS', ...
    'Position',[0.85 0.940 0.13 0.045],'FontSize',10,'FontWeight','bold', ...
    'BackgroundColor',[0.25 0.28 0.35],'ForegroundColor','w', ...
    'Callback',@(~,~) setappdata(fig,'reset',true));
setappdata(fig,'mainButtons',[btnRecal btnReset]);   % disabled while calibrating (Enter must not press them)
setappdata(fig,'calMode',false);
setappdata(fig,'key','');
set(fig,'WindowKeyPressFcn',@(~,e) onKey(fig,e));

%% ---- top cards ----
cardNames  = {'ZONE STATUS','HUMAN ACTIVITY','WHO IS IT','ENTRY COUNT','STRANGER ALERTS','FRAME RATE'};
cardValues = {'NORMAL','EMPTY','-','0','0','0 /s'};
cardVal = gobjects(1,6);
for i = 1:6
    x = 0.015 + (i-1)*0.1635;
    p = uipanel(fig,'Units','normalized','Position',[x 0.815 0.155 0.085], ...
        'BackgroundColor',CARD,'BorderType','line','HighlightColor',EDGE);
    T(p,cardNames{i},[0.05 0.60 0.90 0.30],TXT2,CARD,9,'bold','center');
    cardVal(i) = T(p,cardValues{i},[0.05 0.08 0.90 0.50],CYAN,CARD,16,'bold','center');
end

%% ---- 3D security zone ----
zonePanel = uipanel(fig,'Title','3D LIVE SECURITY ZONE','FontSize',12,'FontWeight','bold', ...
    'ForegroundColor',CYAN,'BackgroundColor',PANEL,'Units','normalized', ...
    'Position',[0.015 0.345 0.475 0.455],'BorderType','line','HighlightColor',EDGE);
axZone = axes('Parent',zonePanel,'Position',[0.03 0.06 0.94 0.88]);
hold(axZone,'on'); grid(axZone,'on'); box(axZone,'on');
set(axZone,'Color',[0.040 0.058 0.090],'XColor',[0.7 0.8 0.9],'YColor',[0.7 0.8 0.9], ...
    'ZColor',[0.7 0.8 0.9],'GridColor',[0.25 0.4 0.5],'GridAlpha',0.35);
xlabel(axZone,'X  (TX to RX)','Color','w');
ylabel(axZone,'Y  (lateral)','Color','w');
zlabel(axZone,'Z  (height)','Color','w');
xlim(axZone,[0 10]); ylim(axZone,[-2.5 2.5]); zlim(axZone,[0 4]);
view(axZone,35,25); axis(axZone,'vis3d');

[gX,gY] = meshgrid(0:1:10,-2:0.5:2);
surf(axZone,gX,gY,zeros(size(gX)),'FaceColor',[0.12 0.17 0.22],'FaceAlpha',0.35, ...
    'EdgeColor',[0.25 0.35 0.42],'EdgeAlpha',0.3);

[sx,sy,sz] = sphere(40);
coverageSurface = surf(axZone,5+4*sx,1.75*sy,1.65+1.25*sz,'FaceColor',[0.05 0.55 0.75], ...
    'FaceAlpha',0.12,'EdgeColor',[0.1 0.7 1],'EdgeAlpha',0.10);
linkLine = plot3(axZone,[1 9],[0 0],[1.5 1.5],'--','Color',CYAN,'LineWidth',2);

plot3(axZone,[1 1],[0 0],[0 2.3],'Color',[0.1 0.7 1],'LineWidth',5);
plot3(axZone,1,0,2.3,'^','MarkerSize',13,'MarkerFaceColor',[0.1 0.7 1],'MarkerEdgeColor','w');
text(axZone,1,0,2.7,'TX','Color',CYAN,'FontSize',12,'FontWeight','bold','HorizontalAlignment','center');
plot3(axZone,[9 9],[0 0],[0 2.3],'Color',GREEN,'LineWidth',5);
plot3(axZone,9,0,2.3,'s','MarkerSize',13,'MarkerFaceColor',GREEN,'MarkerEdgeColor','w');
text(axZone,9,0,2.7,'RX','Color',GREEN,'FontSize',12,'FontWeight','bold','HorizontalAlignment','center');
quiver3(axZone,2.2,0,1.5,1.2,0,0,'Color',CYAN,'LineWidth',2,'MaxHeadSize',0.8);
quiver3(axZone,6.6,0,1.5,1.2,0,0,'Color',CYAN,'LineWidth',2,'MaxHeadSize',0.8);

person = createPerson(axZone);
motionText = text(axZone,5,-1.8,3.65,'WAITING FOR DATA...','Color',TXT2, ...
    'FontSize',11,'FontWeight','bold','HorizontalAlignment','center');
rotate3d(fig,'on');

%% ---- system information ----
infoPanel = uipanel(fig,'Title','SYSTEM INFORMATION','FontSize',12,'FontWeight','bold', ...
    'ForegroundColor',CYAN,'BackgroundColor',PANEL,'Units','normalized', ...
    'Position',[0.495 0.345 0.245 0.455],'BorderType','line','HighlightColor',EDGE);
infoNames = {'Detection','Movement','Presence Score*','Identity','Identity Score*', ...
             'Security Alarm','Person Duration','Last Event','Calibration (test)','CSI Lines ok/bad'};
infoVal = gobjects(1,numel(infoNames));
for i = 1:numel(infoNames)
    y = 0.90 - (i-1)*0.085;
    T(infoPanel,infoNames{i},[0.04 y 0.42 0.07],TXT2,PANEL,10,'normal','left');
    infoVal(i) = T(infoPanel,'WAITING',[0.46 y 0.52 0.07],CYAN,PANEL,10,'bold','left');
end
T(infoPanel,'* model score (RF vote share), NOT a calibrated probability',[0.04 0.005 0.92 0.06],TXT2,PANEL,8,'normal','left');

%% ---- identity score ----
probPanel = uipanel(fig,'Title','IDENTITY MODEL SCORE','FontSize',12,'FontWeight','bold', ...
    'ForegroundColor',CYAN,'BackgroundColor',PANEL,'Units','normalized', ...
    'Position',[0.745 0.345 0.24 0.455],'BorderType','line','HighlightColor',EDGE);
axProb = axes('Parent',probPanel,'Position',[0.34 0.15 0.60 0.72]);
hBar = barh(axProb,1:nP,zeros(1,nP),0.6);      % for barh the VALUES live in YData
hBar.FaceColor = 'flat'; hBar.CData = cfg.personColor;
set(axProb,'Color',[0.06 0.09 0.14],'XColor',[0.7 0.8 0.9],'YColor',[0.85 0.95 1], ...
    'YTick',1:nP,'YTickLabel',cfg.people,'YDir','reverse', ...
    'XLim',[0 1],'GridColor',[0.3 0.4 0.5],'XGrid','on');
xlabel(axProb,'model score (not calibrated)','Color',[0.7 0.8 0.9]);

%% ---- event log ----
T(fig,'SECURITY EVENT LOG',[0.015 0.295 0.30 0.035],CYAN,BG,12,'bold','left');
eventList = uicontrol(fig,'Style','listbox','Units','normalized', ...
    'Position',[0.015 0.030 0.30 0.265],'BackgroundColor',CARD, ...
    'ForegroundColor',[0.85 0.95 1],'FontSize',10,'String',{'SYSTEM STARTED'});
setappdata(fig,'eventList',eventList);

%% ---- CSI heat-map ----
heatPanel = uipanel(fig,'Title','LIVE CSI HEAT-MAP (change per subcarrier)','FontSize',11, ...
    'ForegroundColor',CYAN,'BackgroundColor',PANEL,'Units','normalized', ...
    'Position',[0.325 0.030 0.315 0.30],'BorderType','line','HighlightColor',EDGE);
axHeat = axes('Parent',heatPanel,'Position',[0.11 0.18 0.85 0.68]);
hHeat = imagesc(axHeat,zeros(64,cfg.windowSize));
set(axHeat,'YDir','normal','Color',[0.06 0.09 0.14],'XColor',[0.7 0.8 0.9],'YColor',[0.7 0.8 0.9]);
colormap(axHeat,'jet');
xlabel(axHeat,'frame (recent window)'); ylabel(axHeat,'subcarrier');

%% ---- activity graph ----
graphPanel = uipanel(fig,'Title','LIVE CSI ACTIVITY','FontSize',11, ...
    'ForegroundColor',CYAN,'BackgroundColor',PANEL,'Units','normalized', ...
    'Position',[0.645 0.030 0.34 0.30],'BorderType','line','HighlightColor',EDGE);
axGraph = axes('Parent',graphPanel,'Position',[0.11 0.18 0.85 0.68]);
hold(axGraph,'on');
activityHistory = zeros(1,100);
hGraph = plot(axGraph,1:100,activityHistory,'Color',CYAN,'LineWidth',1.6);
hThrE = plot(axGraph,[1 100],[0 0],'--','Color',GREEN,'LineWidth',1);
hThrM = plot(axGraph,[1 100],[0 0],'--','Color',RED,'LineWidth',1);
grid(axGraph,'on');
set(axGraph,'Color',[0.06 0.09 0.14],'XColor',[0.7 0.8 0.9],'YColor',[0.7 0.8 0.9]);
xlabel(axGraph,'recent prediction windows'); ylabel(axGraph,'motion index (baseline removed)');
legend(axGraph,[hGraph hThrE hThrM],{'motion index','EMPTY level','calibrated threshold'}, ...
    'TextColor','w','Color',PANEL,'Location','northwest','Box','off');

%% ---- calibration overlay (created last = on top) ----
ui.panel = uipanel(fig,'Units','normalized','Position',[0.15 0.20 0.70 0.56], ...
    'BackgroundColor',[0.03 0.05 0.09],'BorderType','line','HighlightColor',CYAN, ...
    'BorderWidth',3,'Visible','off');
ui.title = T(ui.panel,'CALIBRATION',[0.04 0.86 0.92 0.11],CYAN,[0.03 0.05 0.09],16,'bold','center');
ui.instr = T(ui.panel,'',[0.04 0.43 0.92 0.42],'w',[0.03 0.05 0.09],15,'bold','center');
ui.timer = T(ui.panel,'',[0.04 0.33 0.92 0.09],TXT2,[0.03 0.05 0.09],12,'bold','center');
ui.btnGo = uicontrol(ui.panel,'Style','pushbutton','Units','normalized','String','START / NEXT   (ENTER)', ...
    'Position',[0.05 0.17 0.50 0.13],'FontSize',12,'FontWeight','bold', ...
    'BackgroundColor',[0.10 0.45 0.30],'ForegroundColor','w','Visible','off', ...
    'Callback',@(~,~) setappdata(fig,'key','return'));
ui.btnRedo = uicontrol(ui.panel,'Style','pushbutton','Units','normalized','String','REDO PREVIOUS   (R)', ...
    'Position',[0.58 0.17 0.37 0.13],'FontSize',12,'FontWeight','bold', ...
    'BackgroundColor',[0.45 0.30 0.10],'ForegroundColor','w','Visible','off', ...
    'Callback',@(~,~) setappdata(fig,'key','r'));
ui.barAx = axes('Parent',ui.panel,'Position',[0.05 0.05 0.90 0.08],'Color',[0.10 0.14 0.20], ...
    'XLim',[0 1],'YLim',[0 1],'XTick',[],'YTick',[],'Box','on');
ui.bar = patch(ui.barAx,[0 0 0 0],[0 0 1 1],GREEN,'EdgeColor','none');

addEvent(fig,'SYSTEM INITIALIZED');
if ~isempty(D)
    addEvent(fig,sprintf('CSI CHECK: %d valid, %d rejected, first-two-zero %.0f%%',D.N,D.cnt.nBad,D.first2Pct));
end

%% =========================================================
%                     CALIBRATION / MODEL
% ==========================================================
useSaved = false;
if cfg.debugMode
    if strcmp(startChoice,'Use saved calibration'), choice = 'Use saved';
    else,                                           choice = 'New calibration'; end
elseif isfile(cfg.calFile)
    choice = questdlg('A saved calibration was found. Use it, or calibrate again?', ...
        'Calibration','Use saved','New calibration','Use saved');
    if isempty(choice), choice = 'Use saved'; end
else
    choice = 'New calibration';
end
if isfile(cfg.calFile)
    if strcmp(choice,'Use saved')
        try
            S = load(cfg.calFile);
            if isfield(S,'M') && isfield(S.M,'sig') && isequal(S.M.sig,cfg.sig)
                M = S.M; useSaved = true;
                addEvent(fig,['SAVED CALIBRATION LOADED (' M.created ')']);
            else
                addEvent(fig,'SAVED FILE DOES NOT MATCH CURRENT SETTINGS - RECALIBRATING');
            end
        catch
            addEvent(fig,'SAVED FILE UNREADABLE - RECALIBRATING');
        end
    end
end

if ~useSaved && cfg.retrainFromRaw && isfile(cfg.rawFile)
    try
        R0 = load(cfg.rawFile);
        if isequal(R0.people,cfg.people)
            M = trainAll(R0.items,cfg);
            saveCalibration(M,cfg.calFile);
            useSaved = true;
            addEvent(fig,sprintf('RETRAINED FROM RAW RECORDINGS (%s) - TEST: PRESENCE %.0f%% | ID %.0f%%',R0.created,M.acc,M.idAcc));
        else
            addEvent(fig,'RAW FILE IS FOR OTHER PEOPLE - RECORDING AGAIN');
        end
    catch ME
        fprintf('\nRetrain from raw recordings failed: %s\n',ME.message);
        addEvent(fig,'RETRAIN FROM RAW FAILED - RECORDING AGAIN');
    end
end

if ~useSaved
    try
        M = calibrateSystem(s,fig,ui,cfg);
        saveCalibration(M,cfg.calFile);
        addEvent(fig,sprintf('CALIBRATED - TEST: PRESENCE %.0f%% | ID %.0f%%',M.acc,M.idAcc));
    catch ME
        fprintf('\nCalibration stopped: %s\n',ME.message);
        try, delete(s); catch, end
        if ishandle(fig), delete(fig); end
        return;
    end
end
set(infoVal(9),'String',calText(M));
set(hThrE,'YData',[M.actEmpty M.actEmpty]);
set(hThrM,'YData',[M.fl.thr M.fl.thr]);

%% =========================================================
%                       LIVE STATE
% ==========================================================
dataBuffer = [];
frameCounter = 0;
lastPredictionFrame = 0;
scoreHistory = [];
currentClass = 1; candidateClass = 1; candidateCount = 0;
st = initLogic(nP);
fst = initFilter(M.fl); DBuf = zeros(0,M.fl.nv); MBuf = zeros(0,1);   % filter state + aligned buffers
lastEvent = 'SYSTEM STARTED';
personPosition = 5; animationDirection = 1; walkPhase = 0;
tFps = tic; fpsFrames = 0; tBeep = tic;
okLines = 0; badLines = 0; outLines = 0; outLogged = 0;
flushSerial(s);

fprintf('\nDashboard running. Close the window to stop.\n');

%% =========================================================
%                         LIVE LOOP
% ==========================================================
try
    while ishandle(fig)

        %% ---- buttons ----
        if getappdata(fig,'reset')
            setappdata(fig,'reset',false);
            st.entryCount = 0; st.strangerCount = 0;
            set(cardVal(4),'String','0'); set(cardVal(5),'String','0');
            addEvent(fig,'COUNTERS RESET');
        end

        if getappdata(fig,'recal')
            setappdata(fig,'recal',false);
            set(statusTxt,'String','CALIBRATING...','ForegroundColor',ORANGE);
            if st.alarm, cfg.alarmFcn('OFF'); end
            try
                Mnew = calibrateSystem(s,fig,ui,cfg);
                saveCalibration(Mnew,cfg.calFile);
                M = Mnew;
                addEvent(fig,sprintf('RECALIBRATED - TEST: PRESENCE %.0f%% | ID %.0f%%',M.acc,M.idAcc));
                set(infoVal(9),'String',calText(M));
                set(hThrE,'YData',[M.actEmpty M.actEmpty]);
                set(hThrM,'YData',[M.fl.thr M.fl.thr]);
            catch ME
                set(ui.panel,'Visible','off');
                if ~ishandle(fig), break; end
                addEvent(fig,['RECALIBRATION FAILED - OLD MODEL KEPT: ' ME.message]);
            end
            set(statusTxt,'String','ESP32 CONNECTED','ForegroundColor',GREEN);
            cnt = [st.entryCount st.strangerCount];
            st = initLogic(nP); st.entryCount = cnt(1); st.strangerCount = cnt(2);
            dataBuffer = []; scoreHistory = [];
            fst = initFilter(M.fl); DBuf = zeros(0,M.fl.nv); MBuf = zeros(0,1);
            currentClass = 1; candidateClass = 1; candidateCount = 0;
            lastPredictionFrame = frameCounter;
            flushSerial(s);
        end

        %% ---- receive CSI ----
        [newFrames,nBad,rinfo] = readAvailable(s);
        badLines = badLines + nBad;
        if rinfo.nOut > 0                       % never ignore out-of-range values silently
            outLines = outLines + rinfo.nOut;
            if outLogged < 5
                outLogged = outLogged + 1;
                addEvent(fig,['CSI OUT OF RANGE: ' rinfo.outSamples{1}]);
                fprintf('CSI line rejected, value(s) above %d: %s\n',csiAmpMax(),rinfo.outSamples{1});
            end
        end
        if ~isempty(newFrames)
            dataBuffer = [dataBuffer; newFrames]; %#ok<AGROW>
            for q = 1:size(newFrames,1)          % moving-baseline filter, frame by frame
                [fst,dq,mq] = filterStep(fst,newFrames(q,:),M.fl);
                DBuf(end+1,:) = dq; MBuf(end+1,1) = mq; %#ok<AGROW>
            end
            nNew = size(newFrames,1);
            okLines = okLines + nNew;
            frameCounter = frameCounter + nNew;
            fpsFrames = fpsFrames + nNew;
        end
        if toc(tFps) >= 1
            set(cardVal(6),'String',sprintf('%d /s',round(fpsFrames/toc(tFps))));
            set(infoVal(10),'String',sprintf('%d / %d (>%d: %d)',okLines,badLines,csiAmpMax(),outLines));
            fpsFrames = 0; tFps = tic;
        end

        %% ---- prediction ----
        if size(dataBuffer,1) >= cfg.windowSize && ...
                fst.n >= M.fl.warmup + cfg.windowSize && ...
                frameCounter-lastPredictionFrame >= cfg.stepSize

            lastPredictionFrame = frameCounter;
            segment = dataBuffer(end-cfg.windowSize+1:end,:);
            segD = DBuf(end-cfg.windowSize+1:end,:);
            segM = MBuf(end-cfg.windowSize+1:end);

            if windowOK(segment)

                %% stage 1: presence / activity
                feat = extractFeaturesF(segment,M.sel,segD,segM,M.fl);
                scores = getScores(M.presModel,feat,3);

                activity = mean(segM);                      % filtered motion index of this window
                activityHistory = [activityHistory(2:end) activity];
                set(hGraph,'YData',activityHistory);
                ylim(axGraph,[0 max([1 max(activityHistory) M.fl.thr])*1.3]);

                H = segment' - mean(segment',2);
                set(hHeat,'CData',H);
                mm = max(abs(H(:))) + eps;
                set(axHeat,'CLim',[-mm mm]);

                scoreHistory = [scoreHistory; scores]; %#ok<AGROW>
                if size(scoreHistory,1) > 5
                    scoreHistory = scoreHistory(end-4:end,:);
                end
                meanScores = mean(scoreHistory,1);
                [conf,smoothedPrediction] = max(meanScores);
                set(infoVal(3),'String',sprintf('%.0f %%',conf*100));

                if smoothedPrediction == candidateClass
                    candidateCount = candidateCount + 1;
                else
                    candidateClass = smoothedPrediction;
                    candidateCount = 1;
                end
                if candidateCount >= 3
                    currentClass = candidateClass;
                end

                %% stage 2: identity observation
                obs.cls = currentClass; obs.sc = zeros(1,nP); obs.known = false; obs.ratio = Inf;
                if currentClass ~= 1
                    xi = extractIdFeatures(segment,M.valid,segD);
                    xi = xi(M.idSel);
                    obs.sc = getScores(M.idModel,xi,nP);
                    obs.ratio = nearestRatio(xi,M.cent,M.sdw,M.thrP);
                    obs.known = (obs.ratio <= 1) && (max(obs.sc) >= M.thrConf);
                end

                %% stage 3: decision logic (entry / exit / identity / alarm)
                [st,evs,alarmEvt] = logicStep(st,cfg,obs,now*86400);
                for e = 1:numel(evs)
                    addEvent(fig,evs{e});
                    lastEvent = evs{e};
                end
                if strcmp(alarmEvt,'ON'),  cfg.alarmFcn('ON'); tBeep = tic; end
                if strcmp(alarmEvt,'OFF'), cfg.alarmFcn('OFF'); end

                %% ---- display ----
                isKnown = st.occ && ~isempty(st.announced) && ~strcmp(st.announced,'STRANGER');
                if isKnown
                    kidx = find(strcmp(cfg.people,st.announced),1);
                    pcol = cfg.personColor(kidx,:);
                end

                set(cardVal(2),'String',classNames{currentClass},'ForegroundColor',cfg.classColor(currentClass,:));
                set(infoVal(1),'String',classNames{currentClass});
                updateBars(hBar,st,nP,st.occ);

                if currentClass == 1
                    hidePerson(person);
                    set(infoVal(2),'String','NO HUMAN');
                    set(motionText,'String','AREA IS CLEAR','Color',GREEN);
                    set(coverageSurface,'FaceColor',[0.05 0.55 0.75]);
                    set(linkLine,'Color',CYAN);
                else
                    if st.alarm,   col = RED;    lbl = 'STRANGER';
                    elseif isKnown, col = pcol;  lbl = st.announced;
                    else,          col = ORANGE; lbl = 'IDENTIFYING...';
                    end
                    if currentClass == 2
                        personPosition = 5;
                        drawPerson(person,5,0,1.5,col,lbl,0);
                        set(infoVal(2),'String','STATIC');
                        set(motionText,'String',['STATIC - ' lbl],'Color',col);
                    else
                        personPosition = personPosition + 0.12*animationDirection;
                        if personPosition >= 8
                            personPosition = 8; animationDirection = -1;
                        elseif personPosition <= 2
                            personPosition = 2; animationDirection = 1;
                        end
                        walkPhase = walkPhase + 0.6;
                        drawPerson(person,personPosition,0.25*sin(personPosition*1.5),1.5,col,lbl,0.25*sin(walkPhase));
                        set(infoVal(2),'String','MOVING');
                        set(motionText,'String',['MOVING - ' lbl],'Color',col);
                    end
                    set(coverageSurface,'FaceColor',col*0.8);
                    set(linkLine,'Color',col);
                end

                set(cardVal(4),'String',num2str(st.entryCount));
                set(cardVal(5),'String',num2str(st.strangerCount));

                if ~st.occ
                    set(cardVal(1),'String','NORMAL','ForegroundColor',GREEN);
                    set(cardVal(3),'String','-','ForegroundColor',TXT2);
                    set(infoVal(4),'String','-','ForegroundColor',TXT2);
                    set(infoVal(5),'String','-','ForegroundColor',TXT2);
                    set(infoVal(6),'String','ALARM OFF','ForegroundColor',GREEN);
                elseif st.alarm
                    set(cardVal(1),'String','INTRUSION','ForegroundColor',RED);
                    set(cardVal(3),'String','STRANGER','ForegroundColor',RED);
                    set(infoVal(4),'String','STRANGER','ForegroundColor',RED);
                    set(infoVal(5),'String','-','ForegroundColor',RED);
                    set(infoVal(6),'String','ALARM ACTIVE (PC sound)','ForegroundColor',RED);
                elseif isKnown
                    set(cardVal(1),'String','AUTHORIZED','ForegroundColor',GREEN);
                    set(cardVal(3),'String',st.announced,'ForegroundColor',pcol);
                    set(infoVal(4),'String',st.announced,'ForegroundColor',pcol);
                    set(infoVal(5),'String',sprintf('%.0f %%',st.idConf*100),'ForegroundColor',pcol);
                    set(infoVal(6),'String','ALARM OFF','ForegroundColor',GREEN);
                else
                    set(cardVal(1),'String','IDENTIFYING','ForegroundColor',ORANGE);
                    set(cardVal(3),'String','...','ForegroundColor',ORANGE);
                    set(infoVal(4),'String','IDENTIFYING','ForegroundColor',ORANGE);
                    set(infoVal(5),'String','-','ForegroundColor',ORANGE);
                    set(infoVal(6),'String','CHECKING','ForegroundColor',ORANGE);
                end

                if st.occ && ~isnan(st.entryTime)
                    durationText = fmtDur(now*86400 - st.entryTime);
                else
                    durationText = '00:00:00';
                end
                set(infoVal(7),'String',durationText);
                set(infoVal(8),'String',lastEvent);
            end
        end

        %% ---- repeating alarm sound ----
        if st.alarm && toc(tBeep) > cfg.beepPeriod
            cfg.alarmFcn('TICK'); tBeep = tic;
        end

        %% ---- buffer management ----
        if size(dataBuffer,1) > 400
            dataBuffer = dataBuffer(end-300:end,:);
            DBuf = DBuf(end-300:end,:);
            MBuf = MBuf(end-300:end);
        end

        drawnow limitrate;
    end

catch ME
    fprintf('\nSystem stopped: %s\n',ME.message);
    if ishandle(fig)
        addEvent(fig,['ERROR: ' ME.message]);
    end
end

try, cfg.alarmFcn('OFF'); catch, end
try
    if isvalid(s), delete(s); end
catch
end
fprintf('\nSystem stopped.\n');

%% =========================================================
%                     LOCAL FUNCTIONS
% ==========================================================

% ---------------------------------------------------------
%  SERIAL / PARSING
% ---------------------------------------------------------
function flushSerial(s)
    flush(s);
    readAvailable(s,true);       % forget any half-received line
end

function v = csiAmpMax()
% rx_esp32s3.c:  amp = (uint8_t)(sqrtf(re*re + im*im) + 0.5f) with re, im = int8_t (-128..127)
% worst case sqrt(128^2+128^2) = 181.02  ->  181.  Anything above 181 cannot come from this firmware.
    v = 181;
end

function [frames,nBad,info] = readAvailable(s,doReset)
% Non-blocking: reads raw bytes, keeps the incomplete last line for the next call.
% Line types:  CSI,...  (data)  |  STAT,...  (firmware statistics)  |  anything else (boot / log text)
% nBad = rejected CSI lines (malformed + wrong count + out of range). info explains them.
    persistent rest
    if isempty(rest), rest = ''; end
    frames = zeros(0,64); nBad = 0;
    info = struct('nStat',0,'stat',[],'nOther',0,'nOut',0,'nWrong',0, ...
        'outSamples',{{}},'badSamples',{{}},'wrongSamples',{{}},'otherSamples',{{}},'raw',{{}});
    if nargin > 1 && doReset
        rest = ''; return;
    end
    n = s.NumBytesAvailable;
    if n == 0, return; end
    raw = read(s,n,'uint8');
    txt = [rest, char(raw(:)')];
    parts = strsplit(txt,char(10),'CollapseDelimiters',false);
    rest = parts{end};
    if numel(rest) > 2000, rest = ''; end   % garbage without LF
    parts(end) = [];
    for i = 1:numel(parts)
        t = strtrim(parts{i});
        if isempty(t), continue; end
        if strncmp(t,'STAT',4)                       % statistics, NOT csi
            info.nStat = info.nStat + 1;
            stt = parseStatLine(t);
            if ~isempty(stt), info.stat = stt; end
        elseif strncmp(t,'CSI',3)
            [kind,v] = parseCsiLine(t);
            if kind == 1
                frames(end+1,:) = v;                 %#ok<AGROW>
                info.raw{end+1} = t;
            else
                nBad = nBad + 1;
                if kind == -2                        % out of range: record, never ignore silently
                    info.nOut = info.nOut + 1;
                    if numel(info.outSamples) < 5
                        bi = find(v > csiAmpMax());
                        info.outSamples{end+1} = sprintf('index %s = %s',mat2str(bi-1),mat2str(v(bi)));
                    end
                elseif kind == -3
                    info.nWrong = info.nWrong + 1;
                    if numel(info.wrongSamples) < 5
                        info.wrongSamples{end+1} = sprintf('%d values instead of 64',numel(v));
                    end
                elseif numel(info.badSamples) < 5
                    info.badSamples{end+1} = t(1:min(end,80));
                end
            end
        else
            info.nOther = info.nOther + 1;
            if numel(info.otherSamples) < 3
                info.otherSamples{end+1} = t(1:min(end,80));
            end
        end
    end
end

function [kind,v] = parseCsiLine(line)
% kind:  1 valid | 0 not a CSI line | -1 malformed | -2 value above 181 | -3 not 64 values
% Valid = exactly 64 integers (1-3 digits) separated by commas, all <= 181, and the
% re-printed values reproduce the received text exactly (so order and digits are verified).
    v = [];
    line = strtrim(line);
    if isempty(line) || ~strncmp(line,'CSI',3)
        kind = 0; return;
    end
    if isempty(regexp(line,'^CSI(,\d{1,3})+$','once'))
        kind = -1; return;
    end
    v = sscanf(line(5:end),'%d,')';          % line(5) is the first value (after 'CSI,')
    if numel(v) ~= 64, kind = -3; return; end
    if any(v > csiAmpMax()), kind = -2; return; end
    if ~strcmp(line,['CSI' sprintf(',%d',v)])
        kind = -1; v = []; return;
    end
    kind = 1;
end

function s = parseStatLine(line)
% 'STAT,rx=..,printed=..,dropped=..,queued=..,mg=..,ct=..,da=..,mi=..,txf=..,txrate=..,txrssi=..'
    s = [];
    tok = regexp(line,'(\w+)=(-?\d+)','tokens');
    if isempty(tok), return; end
    s = struct();
    for i = 1:numel(tok)
        s.(tok{i}{1}) = str2double(tok{i}{2});
    end
end

% ---------------------------------------------------------
%  CSI DATA VALIDATION / DEBUG STAGE
% ---------------------------------------------------------
function c = newCounters()
    c = struct('nBad',0,'nOut',0,'nWrong',0,'nStat',0,'nOther',0,'stat',[], ...
        'outSamples',{{}},'badSamples',{{}},'wrongSamples',{{}},'otherSamples',{{}},'secs',0);
end

function c = addCounters(c,nb,ri)
    c.nBad = c.nBad + nb; c.nOut = c.nOut + ri.nOut; c.nWrong = c.nWrong + ri.nWrong;
    c.nStat = c.nStat + ri.nStat; c.nOther = c.nOther + ri.nOther;
    if ~isempty(ri.stat), c.stat = ri.stat; end
    c.outSamples   = capCat(c.outSamples,ri.outSamples,5);
    c.badSamples   = capCat(c.badSamples,ri.badSamples,5);
    c.wrongSamples = capCat(c.wrongSamples,ri.wrongSamples,5);
    c.otherSamples = capCat(c.otherSamples,ri.otherSamples,3);
end

function a = capCat(a,b,n)
    for i = 1:numel(b)
        if numel(a) < n, a{end+1} = b{i}; end %#ok<AGROW>
    end
end

function D = analyzePackets(frames,raws,cnt,cfg)
% Pure analysis of the collected valid packets (no assumptions: it only measures).
    D.N = size(frames,1); D.cnt = cnt; D.frames = frames; D.raws = raws;
    D.warn = {}; D.critical = false; D.recommendedSkip = 0; D.first2Pct = NaN;
    D.zeroFrac = zeros(1,64); D.alwaysZero = []; D.active = [];
    if D.N == 0
        D.warn{end+1} = 'No valid CSI packet was received.';
        D.critical = true;
        return;
    end
    D.nVals = size(frames,2) * ones(D.N,1);
    D.min = min(frames,[],2); D.max = max(frames,[],2); D.mean = mean(frames,2);
    D.nZero = sum(frames == 0,2);
    D.v1zero = frames(:,1) == 0; D.v2zero = frames(:,2) == 0;
    D.first2 = D.v1zero & D.v2zero;                 % BOTH first values are zero
    D.first2Pct = 100*mean(D.first2);
    D.zeroFrac = mean(frames == 0,1);               % per subcarrier index
    D.alwaysZero = find(D.zeroFrac == 1) - 1;       % 0-based indices
    D.active = find(D.zeroFrac <= 0.05);            % 1-based, non-zero in >= 95 % of packets
    D.rt = false(D.N,1);
    for k = 1:D.N
        D.rt(k) = k <= numel(raws) && strcmp(raws{k},['CSI' sprintf(',%d',frames(k,:))]);
    end
    D.allZeroPk = sum(D.max == 0);
    D.constPk   = sum(D.max == D.min & D.max > 0);
    D.identPairs = 0; D.acrossStd = NaN;
    if D.N > 1
        D.identPairs = sum(all(diff(frames,1,1) == 0,2));
        if ~isempty(D.active)
            sd = std(frames,0,1);
            D.acrossStd = mean(sd(D.active));
        end
    end

    if D.allZeroPk > 0
        D.warn{end+1} = sprintf('%d of %d packets are entirely zero.',D.allZeroPk,D.N);
    end
    if D.allZeroPk == D.N, D.critical = true; end
    if D.constPk > 0
        D.warn{end+1} = sprintf('%d packet(s) have one constant non-zero value.',D.constPk);
    end
    if D.N > 1 && D.identPairs == D.N-1
        D.warn{end+1} = 'ALL packets are identical - the stream looks frozen / repeated.';
        D.critical = true;
    elseif D.N > 1 && ~isnan(D.acrossStd) && D.acrossStd < 0.3
        D.warn{end+1} = sprintf('Very low variation across packets (mean std %.2f).',D.acrossStd);
    end
    if numel(D.active) < 20
        D.warn{end+1} = sprintf('Only %d active subcarriers (training needs >= 20).',numel(D.active));
        D.critical = true;
    end
    if cnt.nOut > 0
        D.warn{end+1} = sprintf('%d CSI line(s) had values above %d (rejected, logged).',cnt.nOut,csiAmpMax());
    end
    if cnt.nWrong > 0
        D.warn{end+1} = sprintf('%d CSI line(s) did not have 64 values (cut or merged).',cnt.nWrong);
    end
    if any(~D.rt)
        D.warn{end+1} = sprintf('%d packet(s): re-printed values differ from the raw line.',sum(~D.rt));
    end
    if ~isempty(cnt.stat)
        if isfield(cnt.stat,'dropped') && cnt.stat.dropped > 0
            D.warn{end+1} = sprintf('Firmware queue dropped %d CSI frames (STAT dropped).',cnt.stat.dropped);
        end
        if isfield(cnt.stat,'txf') && isfield(cnt.stat,'txrate') && cnt.stat.txf > 0 && cnt.stat.txrate <= 3
            D.warn{end+1} = 'STAT txrate 0..3 = CCK/11b frames: they carry no CSI.';
        end
    end

    % data-driven suggestion only - nothing is skipped unless the data shows zeros there
    if D.first2Pct/100 >= cfg.firstZeroTol, D.recommendedSkip = 2; else, D.recommendedSkip = 0; end
end

function L = buildDebugSummary(D,cfg)
    c = D.cnt;
    L = {};
    L{end+1} = sprintf('Valid CSI packets collected : %d   (%.1f s)',D.N,c.secs);
    L{end+1} = sprintf('Rejected CSI lines          : %d  = malformed %d + wrong count %d + out of range (>%d) %d', ...
        c.nBad,c.nBad-c.nOut-c.nWrong,c.nWrong,csiAmpMax(),c.nOut);
    L{end+1} = sprintf('STAT lines (statistics)     : %d   | other lines (logs/boot): %d',c.nStat,c.nOther);
    if ~isempty(c.stat)
        f = fieldnames(c.stat); txt = '';
        for i = 1:numel(f), txt = [txt sprintf('%s=%g ',f{i},c.stat.(f{i}))]; end %#ok<AGROW>
        L{end+1} = ['Latest firmware STAT        : ' txt];
    end
    for i = 1:numel(c.outSamples),   L{end+1} = ['  out-of-range example : ' c.outSamples{i}]; end %#ok<AGROW>
    for i = 1:numel(c.wrongSamples), L{end+1} = ['  wrong-count example  : ' c.wrongSamples{i}]; end %#ok<AGROW>
    for i = 1:numel(c.badSamples),   L{end+1} = ['  malformed example    : ' c.badSamples{i}]; end %#ok<AGROW>
    for i = 1:numel(c.otherSamples), L{end+1} = ['  other line example   : ' c.otherSamples{i}]; end %#ok<AGROW>
    if D.N == 0
        for i = 1:numel(D.warn), L{end+1} = ['!! ' D.warn{i}]; end %#ok<AGROW>
        L{end+1} = 'Check: RX board running, TX board on the same channel, TX MAC matches FILTER_BY_MAC, COM port/baud.';
        return;
    end
    L{end+1} = sprintf('Values per packet           : %d in %d of %d accepted packets (64 expected)',D.nVals(1),sum(D.nVals==64),D.N);
    L{end+1} = sprintf('Value range seen            : %d .. %d   (firmware maximum possible: %d)',min(D.min),max(D.max),csiAmpMax());
    L{end+1} = sprintf('First two values BOTH zero  : %d of %d packets = %.1f %%',sum(D.first2),D.N,D.first2Pct);
    L{end+1} = sprintf('   first value zero: %.1f %% | second value zero: %.1f %%',100*mean(D.v1zero),100*mean(D.v2zero));
    L{end+1} = sprintf('Zeros per packet            : mean %.1f (min %d, max %d)',mean(D.nZero),min(D.nZero),max(D.nZero));
    if isempty(D.alwaysZero)
        L{end+1} = 'Always-zero indices (0-based): none';
    else
        L{end+1} = ['Always-zero indices (0-based): ' mat2str(D.alwaysZero)];
    end
    L{end+1} = sprintf('Active subcarriers          : %d / 64 (non-zero in >= 95 %% of packets)',numel(D.active));
    L{end+1} = sprintf('Raw line == extracted values: %d / %d packets (order + digits verified)',sum(D.rt),D.N);
    L{end+1} = sprintf('Variation                   : all-zero pk %d | constant pk %d | identical consecutive pairs %d | mean std across packets %.2f', ...
        D.allZeroPk,D.constPk,D.identPairs,D.acrossStd);
    L{end+1} = sprintf('Suggested cfg.skipFirst     : %d  (data-driven; cfg.skipFirst = ''auto''. Force 0 or 2 to override)',D.recommendedSkip);
    L{end+1} = sprintf('NOTE: only %d packets - the percentages are rough. Raise cfg.debugPackets for a better estimate.',D.N);
    if isempty(D.warn)
        L{end+1} = 'No warnings.';
    else
        for i = 1:numel(D.warn), L{end+1} = ['!! ' D.warn{i}]; end %#ok<AGROW>
    end
end

function txt = debugDialogText(D,cfg)
    txt = {sprintf('Valid CSI packets: %d | rejected: %d (out of range: %d) | STAT lines: %d', ...
               D.N,D.cnt.nBad,D.cnt.nOut,D.cnt.nStat), ...
           sprintf('First two values both zero: %.0f %% of packets', D.first2Pct), ...
           sprintf('Active subcarriers: %d / 64 | always-zero indices: %d',numel(D.active),numel(D.alwaysZero)), ...
           sprintf('Suggested skip of first subcarriers: %d',D.recommendedSkip)};
    if isempty(D.warn)
        txt{end+1} = 'Warnings: none';
    else
        txt{end+1} = sprintf('WARNINGS: %d  (details in the window / Command Window)',numel(D.warn));
    end
    txt{end+1} = '';
    txt{end+1} = 'Start calibration now?';
end

function ch = csiStartDialog(D,cfg)
    msg = debugDialogText(D,cfg);
    if D.critical, def = 'Cancel'; else, def = 'Start Calibration'; end
    if isfile(cfg.calFile)
        ch = questdlg(msg,'CSI validation','Start Calibration','Use saved calibration','Cancel',def);
    else
        ch = questdlg(msg,'CSI validation','Start Calibration','Cancel',def);
    end
    if isempty(ch), ch = 'Cancel'; end
end

function D = csiDebugStage(s,cfg)
    BG = [0.05 0.065 0.10]; CYAN = [0.10 0.85 1.00]; TXT2 = [0.65 0.75 0.85];
    f = figure('Name','CSI Data Validation (Debug Mode)','NumberTitle','off','Color',BG, ...
        'Position',[60 50 1250 820],'MenuBar','none','ToolBar','none');
    uicontrol(f,'Style','text','Units','normalized','String','CSI DATA VALIDATION  -  DEBUG MODE', ...
        'Position',[0.02 0.93 0.70 0.06],'ForegroundColor',CYAN,'BackgroundColor',BG, ...
        'FontSize',20,'FontWeight','bold','HorizontalAlignment','left');
    hStat = uicontrol(f,'Style','text','Units','normalized','String','Waiting for CSI packets...', ...
        'Position',[0.02 0.89 0.96 0.04],'ForegroundColor',TXT2,'BackgroundColor',BG, ...
        'FontSize',12,'HorizontalAlignment','left');
    drawnow;

    flushSerial(s);
    frames = zeros(0,64); raws = {};
    cnt = newCounters();
    t0 = tic;
    while size(frames,1) < cfg.debugPackets && toc(t0) < cfg.debugTimeout && ishandle(f)
        [nf,nb,ri] = readAvailable(s);
        cnt = addCounters(cnt,nb,ri);
        if ~isempty(nf)
            take = min(size(nf,1),cfg.debugPackets - size(frames,1));
            frames = [frames; nf(1:take,:)];          %#ok<AGROW>
            raws = [raws, ri.raw(1:take)];            %#ok<AGROW>
        end
        if ishandle(hStat)
            set(hStat,'String',sprintf('Collecting valid CSI packets: %d / %d   |   rejected %d   |   STAT lines %d   |   other lines %d   |   %.0f s', ...
                size(frames,1),cfg.debugPackets,cnt.nBad,cnt.nStat,cnt.nOther,toc(t0)));
        end
        drawnow limitrate; pause(0.02);
    end
    cnt.secs = toc(t0);
    D = analyzePackets(frames,raws,cnt,cfg);
    D.fig = f;
    if ishandle(f)
        set(hStat,'String','Validation finished - review the results, then answer the question.');
        drawDebugFigure(f,D,cfg);
        drawnow;
    end
    printDebugReport(D,cfg);
end

function drawDebugFigure(f,D,cfg)
    BG = [0.05 0.065 0.10]; PANEL = [0.075 0.10 0.155]; CARD = [0.095 0.13 0.195];
    CYAN = [0.10 0.85 1.00]; ORANGE = [1.00 0.65 0.10]; AX = [0.7 0.8 0.9];
    L = buildDebugSummary(D,cfg);
    if D.N > 0
        nShow = min(D.N,cfg.debugShow);
        rows = cell(nShow,9);
        for k = 1:nShow
            rows(k,:) = {k, D.nVals(k), D.min(k), D.max(k), sprintf('%.2f',D.mean(k)), D.nZero(k), ...
                sprintf('%d , %d',D.frames(k,1),D.frames(k,2)), yesno(D.first2(k)), yesno(D.rt(k))};
        end
        uitable('Parent',f,'Units','normalized','Position',[0.02 0.57 0.96 0.31],'Data',rows, ...
            'ColumnName',{'Packet','Values','Min','Max','Mean','Zeros','v0 , v1','First two = 0 ?','Raw = extracted'}, ...
            'FontSize',12,'BackgroundColor',[0.10 0.14 0.20; 0.12 0.17 0.24],'ForegroundColor',[0.9 0.95 1]);
        ax1 = axes('Parent',f,'Position',[0.06 0.34 0.42 0.17]);
        plot(ax1,0:63,mean(D.frames,1),'-o','Color',CYAN,'MarkerSize',3);
        grid(ax1,'on'); xlim(ax1,[-1 64]);
        set(ax1,'Color',[0.06 0.09 0.14],'XColor',AX,'YColor',AX,'GridColor',[0.3 0.4 0.5]);
        title(ax1,'Mean amplitude per subcarrier index (collected packets)','Color','w','FontSize',10);
        xlabel(ax1,'subcarrier index (0-based)'); ylabel(ax1,'amplitude');
        ax2 = axes('Parent',f,'Position',[0.56 0.34 0.40 0.17]);
        bar(ax2,0:63,100*D.zeroFrac,'FaceColor',ORANGE);
        grid(ax2,'on'); xlim(ax2,[-1 64]); ylim(ax2,[0 105]);
        set(ax2,'Color',[0.06 0.09 0.14],'XColor',AX,'YColor',AX,'GridColor',[0.3 0.4 0.5]);
        title(ax2,'How often each index is zero (%)','Color','w','FontSize',10);
        xlabel(ax2,'subcarrier index (0-based)'); ylabel(ax2,'% of packets');
    end
    uicontrol(f,'Style','listbox','Units','normalized','Position',[0.02 0.02 0.96 0.27],'String',L, ...
        'FontName','Courier New','FontSize',10,'BackgroundColor',CARD,'ForegroundColor',[0.85 0.95 1]);
end

function t = yesno(b)
    if b, t = 'YES'; else, t = 'NO'; end
end

function printDebugReport(D,cfg)
    fprintf('\n================ CSI DATA VALIDATION ================\n');
    L = buildDebugSummary(D,cfg);
    for i = 1:numel(L), fprintf('%s\n',L{i}); end
    if D.N > 0
        fprintf('\nFirst %d packets (raw line -> extracted values):\n',min(5,D.N));
        for k = 1:min(5,D.N)
            r = ''; if k <= numel(D.raws), r = D.raws{k}; end
            fprintf(' #%d raw      : %s%s\n',k,r(1:min(end,72)),repmat('...',1,numel(r)>72));
            fprintf('    extracted: n=%d  min=%d  max=%d  mean=%.2f  zeros=%d | first 6: %s | last 4: %s\n', ...
                D.nVals(k),D.min(k),D.max(k),D.mean(k),D.nZero(k), ...
                mat2str(D.frames(k,1:6)),mat2str(D.frames(k,end-3:end)));
        end
    end
    fprintf('=====================================================\n');
end

function runParserSelfTest(cfg)
    good = ['CSI' sprintf(',%d',mod(1:64,150))];
    big  = ['CSI' sprintf(',%d',[mod(1:63,150) 182])];
    big2 = ['CSI' sprintf(',%d',[250 mod(2:64,150)])];
    T = { good,1; [good char(13)],1; good(1:end-4),-3; [good ',5'],-3; big,-2; big2,-2; ...
          'CSI,1,2,x',-1; 'CSI,RSSI=-40,LEN=128,DATA=1',-1; ['CSI' sprintf(',%d',[-3 mod(2:64,150)])],-1; ...
          'STAT,rx=1,printed=2',0; 'I (123) wifi: something',0; '',0; 'CSI',0+(-1)*0 };
    T{end,2} = -1;
    fprintf('\n=========== PARSER SELF TEST ===========\n');
    ok = 0;
    for i = 1:size(T,1)
        k = parseCsiLine(T{i,1});
        p = (k == T{i,2}); ok = ok + p;
        fprintf('case %2d: kind %2d (expected %2d)  %s\n',i,k,T{i,2},ifelse(p,'PASS','FAIL'));
    end
    st = parseStatLine('STAT,rx=100,printed=50,dropped=0,queued=1,mg=0,ct=0,da=100,mi=0,txf=100,txrate=11,txrssi=-45');
    p = isstruct(st) && st.rx==100 && st.dropped==0 && st.txrssi==-45 && st.txrate==11;
    fprintf('STAT line parsed as statistics                          %s\n',ifelse(p,'PASS','FAIL')); ok = ok + p;

    % analysis on synthetic packets: intermittent first_word_invalid + a frozen stream
    rng(3);
    base = 60 + 20*sin((1:64)/6); base([1 29:38]) = 0;
    fr = max(0,round(repmat(base,10,1) + 2*randn(10,64)));
    fr([3 7],1:2) = 0;                                  % 2 of 10 packets have first two = 0
    raws = arrayfun(@(k) ['CSI' sprintf(',%d',fr(k,:))],1:10,'UniformOutput',false);
    c = newCounters(); c.secs = 1;
    D = analyzePackets(fr,raws,c,cfg);
    p = abs(D.first2Pct-20) < 1e-9 && D.recommendedSkip == 2 && D.N == 10 && all(D.rt) && ~D.critical;
    fprintf('first-two-zero ratio = 20%% and skip recommended         %s\n',ifelse(p,'PASS','FAIL')); ok = ok + p;
    fr2 = max(0,round(repmat(base,10,1) + 2*randn(10,64))); fr2(:,1:2) = max(1,fr2(:,1:2));
    D2 = analyzePackets(fr2,{},c,cfg);
    p = D2.first2Pct == 0 && D2.recommendedSkip == 0;
    fprintf('no zeros in first two -> nothing is skipped            %s\n',ifelse(p,'PASS','FAIL')); ok = ok + p;
    D3 = analyzePackets(repmat(fr(1,:),10,1),{},c,cfg);
    p = D3.critical && any(~cellfun(@isempty,strfind(D3.warn,'identical')));
    fprintf('frozen / repeated stream is flagged                    %s\n',ifelse(p,'PASS','FAIL')); ok = ok + p;
    D4 = analyzePackets(zeros(10,64),{},c,cfg);
    p = D4.critical && D4.allZeroPk == 10;
    fprintf('all-zero stream is flagged                             %s\n',ifelse(p,'PASS','FAIL')); ok = ok + p;
    fprintf('%d / %d parser/analysis checks passed.\n',ok,size(T,1)+5);
end

function ok = windowOK(seg)
% reject windows that cannot be normalised (dead / all-zero stream)
    ok = all(isfinite(seg(:))) && mean(seg(:)) >= 1;
end

% ---------------------------------------------------------
%  FEATURES
% ---------------------------------------------------------
function f = extractFeatures(seg,sel)          % presence features (stage 1) - raw window
    sd = std(seg,0,1);
    md = mean(abs(diff(seg,1,1)),1);
    fm = mean(seg,2);
    f = [sd(sel.std), md(sel.diff), ...
         mean(sd), mean(md), median(md), std(diff(fm)), var(fm)];
end

function f = extractFeaturesF(seg,sel,Dwin,Mwin,fl)
% Presence features = the raw features above + 6 FILTER features:
%   mean std / mean |diff| of the baseline-removed signal, motion index (mean/max/std)
%   relative to the calibrated threshold, and how far the window's mean profile is
%   from the EMPTY-room profile (static-person detector).
    f0  = extractFeatures(seg,sel);
    sdD = std(Dwin,0,1);
    mdD = mean(abs(diff(Dwin,1,1)),1);
    f = [f0, mean(sdD), mean(mdD), ...
         mean(Mwin)/fl.thr, max(Mwin)/fl.thr, std(Mwin)/fl.thr, ...
         shapeDev(seg,fl)/fl.refDev0];
end

function d = shapeDev(seg,fl)
% deviation of the window's mean amplitude PROFILE (scale-free) from the empty-room profile
    sh = mean(seg(:,fl.valid),1);
    sh = sh / (mean(sh) + eps);
    d  = mean(abs(sh - fl.refShape));
end

function f = extractIdFeatures(seg,valid,Dwin)  % identity features (stage 2)
% Only subcarriers that carry signal are used (valid mask from calibration).
% Amplitudes are non-negative, so mean(abs()) is the true level; it is used
% as the gain normaliser (g >= 1 is guaranteed by windowOK).
% Static profile comes from the RAW window (an EMA baseline would erase it);
% fluctuation features are added both raw and baseline-removed (Dwin).
    s  = seg(:,valid);
    g  = mean(abs(s(:))) + eps;
    mu = mean(s,1);  mu = (mu - mean(mu)) / g;        % amplitude profile   (nv)
    sd = std(s,0,1) / g;                              % fluctuation          (nv)
    md = mean(abs(diff(s,1,1)),1) / g;                % mean |delta|         (nv)
    fm = mean(s,2);  fm = fm - mean(fm);
    sp = abs(fft(fm));  sp = sp(2:21);
    sp = sp / (sum(sp) + eps);                        % rhythm / gait spectrum (20)
    sdD = std(Dwin,0,1) / g;                          % filtered fluctuation   (nv)
    mdD = mean(abs(diff(Dwin,1,1)),1) / g;            % filtered mean |delta|  (nv)
    f  = [mu, sd, md, sp(:)', sdD, mdD];
end

function g = featureGroups(nv)
% 1 profile | 2 std | 3 |diff| | 4 rhythm | 5 std (filtered) | 6 |diff| (filtered)
    g = [ones(1,nv), 2*ones(1,nv), 3*ones(1,nv), 4*ones(1,20), 5*ones(1,nv), 6*ones(1,nv)];
end

% ---------------------------------------------------------
%  FILTERS (csi_visualizer.m): moving baseline removal + motion index
% ---------------------------------------------------------
function st = initFilter(fl)
    st.n = 0; st.base = zeros(1,fl.nv); st.ms = 0;
end

function [st,d,ms] = filterStep(st,x,fl)
% one frame:  delta = x - baseline ; baseline <- EMA (running mean during warm-up)
%             motion index = mean|delta| smoothed  (ms = smooth*ms + (1-smooth)*m)
    xv = x(fl.valid);
    st.n = st.n + 1;
    if st.n == 1, st.base = xv; end
    d = xv - st.base;
    a = max(fl.alpha, 1/st.n);
    st.base = (1-a)*st.base + a*xv;
    m = mean(abs(d));
    if st.n == 1
        st.ms = m;
    else
        st.ms = fl.smooth*st.ms + (1-fl.smooth)*m;
    end
    ms = st.ms;
end

function P = prepareStream(frames,fl)
% same code path as the live loop (frame by frame) -> calibration and live match exactly
    T = size(frames,1);
    P.D = zeros(T,fl.nv); P.Ms = zeros(T,1);
    st = initFilter(fl);
    for t = 1:T
        [st,d,ms] = filterStep(st,frames(t,:),fl);
        P.D(t,:) = d; P.Ms(t) = ms;
    end
end

function fl = makeFilter(items,valid,cfg,maxRound)
% Reference values from the EMPTY recordings of rounds 1..maxRound only:
%   refShape : mean amplitude profile of the empty room
%   thr      : motion threshold  = mean + thrK*std of the motion index (visualizer rule)
%   refDev0  : typical deviation of an EMPTY window from refShape
    fl.valid = valid; fl.nv = nnz(valid);
    fl.alpha = cfg.flt.alpha; fl.warmup = cfg.flt.warmup; fl.smooth = cfg.flt.smooth;
    E = items([items.label] == 1 & [items.round] >= 1 & [items.round] <= maxRound);
    if isempty(E), error('No EMPTY recording found to build the filter reference.'); end
    allE = vertcat(E.data);
    shape = mean(allE(:,valid),1);
    fl.refShape = shape / (mean(shape) + eps);
    ms = zeros(0,1); dv = zeros(0,1);
    w0 = fl.warmup + 1;
    for k = 1:numel(E)
        P = prepareStream(E(k).data,fl);
        ms = [ms; P.Ms(w0:end)]; %#ok<AGROW>
        d = E(k).data;
        for w = w0:cfg.calStep:(size(d,1)-cfg.windowSize+1)
            dv(end+1,1) = shapeDev(d(w:w+cfg.windowSize-1,:),fl); %#ok<AGROW>
        end
    end
    fl.motionMean = mean(ms); fl.motionStd = std(ms);
    fl.thr = max(cfg.flt.minThr, fl.motionMean + cfg.flt.thrK*fl.motionStd);
    fl.refDev0 = max(median(dv),1e-6);
end

function onKey(fig,e)
% key handler of the dashboard window: only active while the calibration screens are shown
    if ishandle(fig) && isequal(getappdata(fig,'calMode'),true)
        setappdata(fig,'key',e.Key);
    end
end

function r = nearestRatio(x,cent,sdw,thrP)
% distance to each person's centroid (in within-person std units) divided by
% that person's own limit; r <= 1 means "inside at least one known person".
    nC = size(cent,1);
    r = Inf;
    for k = 1:nC
        d = sqrt(mean(((x - cent(k,:)) ./ sdw).^2));
        r = min(r, d / thrP(k));
    end
end

function d = distToCent(x,c,sdw)
    d = sqrt(mean(((x - c) ./ sdw).^2));
end

function sc = getScores(model,x,nC)
% model scores ordered by numeric class label 1..nC
    [~,s] = predict(model,x);
    cn = str2double(model.ClassNames);
    sc = zeros(size(s,1),nC);
    sc(:,cn) = s;
end

function sc = fisherScore(F,L)
    mu = mean(F,1); num = 0; den = 0;
    for c = unique(L)'
        Fc = F(L==c,:); nc = size(Fc,1);
        num = num + nc*(mean(Fc,1)-mu).^2;
        den = den + nc*var(Fc,0,1);
    end
    sc = num ./ (den + eps);
end

% ---------------------------------------------------------
%  DECISION LOGIC  (pure functions - testable without hardware)
% ---------------------------------------------------------
function st = initLogic(nP)
    st.init = false;
    st.occ = false; st.occCnt = 0; st.emptyCnt = 0;
    st.entryTime = NaN; st.entryCount = 0; st.strangerCount = 0;
    st.alarm = false; st.visitStranger = false;
    st.nP = nP;
    st = resetId(st);
end

function st = resetId(st)
    st.idHist = zeros(0,st.nP+1);   % [model scores per person , known flag]
    st.announced = ''; st.decCand = ''; st.decCount = 0;
    st.idConf = 0; st.visitStranger = false;
end

function [dec,conf] = voteDecision(H,cfg)
% Vote over the last windows: IDENTIFYING / STRANGER / <person name>
    nP = numel(cfg.people);
    dec = 'IDENTIFYING'; conf = 0;
    if size(H,1) < cfg.idMinWin, return; end
    fk = mean(H(:,end));
    if fk <= cfg.strangerFrac
        dec = 'STRANGER'; return;
    elseif fk < cfg.knownFrac
        return;                      % undecided band: neither known nor stranger yet
    end
    ms = mean(H(H(:,end)==1,1:nP),1);
    if isempty(ms) || sum(ms) <= 0, return; end
    [~,k] = max(ms);
    conf = ms(k)/sum(ms);
    if conf >= cfg.minPersonShare
        dec = cfg.people{k};
    end
end

function [st,evs,alarmEvt] = logicStep(st,cfg,obs,t)
% obs: cls (1 empty / 2 static / 3 moving), sc (1 x nP model scores), known (bool)
% t  : time in seconds.  Returns events to log and 'ON'/'OFF' when the alarm changes.
    evs = {}; alarmEvt = '';
    nP = numel(cfg.people);
    occNow = obs.cls ~= 1;

    if ~st.init
        st.init = true;
        if occNow
            st.occ = true; st.entryTime = t;       % not counted as an entry
            evs{end+1} = 'AREA OCCUPIED AT STARTUP';
        end
    end

    if occNow
        st.occCnt = st.occCnt + 1; st.emptyCnt = 0;
    else
        st.emptyCnt = st.emptyCnt + 1; st.occCnt = 0;
    end

    % ---- entry / exit (debounced, counted once per transition) ----
    if ~st.occ && st.occCnt >= cfg.enterConfirm
        st.occ = true;
        st.entryCount = st.entryCount + 1;
        st.entryTime = t;
        evs{end+1} = 'PERSON ENTERED - IDENTIFYING';
    elseif st.occ && st.emptyCnt >= cfg.exitConfirm
        who = st.announced; if isempty(who), who = 'UNIDENTIFIED'; end
        evs{end+1} = sprintf('PERSON EXITED - %s - after %s',who,fmtDur(t - st.entryTime));
        if st.alarm
            st.alarm = false; alarmEvt = 'OFF';
            evs{end+1} = 'ALARM STOPPED - AREA EMPTY';
        end
        st = resetId(st);
        st.occ = false; st.entryTime = NaN;
    end

    if ~st.occ && ~occNow
        st.idHist = zeros(0,nP+1);        % drop evidence gathered during a short blip
        st.decCand = ''; st.decCount = 0;
    end

    % ---- identity ----
    if occNow
        st.idHist = [st.idHist; obs.sc(:)', double(obs.known)];
        if size(st.idHist,1) > cfg.idWin
            st.idHist = st.idHist(end-cfg.idWin+1:end,:);
        end
        [dec,conf] = voteDecision(st.idHist,cfg);
        if conf > 0, st.idConf = conf; end

        if strcmp(dec,st.decCand)
            st.decCount = st.decCount + 1;
        else
            st.decCand = dec; st.decCount = 1;
        end

        if st.occ && ~strcmp(dec,'IDENTIFYING') && ~strcmp(dec,st.announced)
            if strcmp(dec,'STRANGER')
                need = cfg.strangerConfirm;
            elseif isempty(st.announced)
                need = cfg.knownConfirm;
            elseif strcmp(st.announced,'STRANGER')
                need = cfg.revokeConfirm;
            else
                need = cfg.switchConfirm;
            end
            if st.decCount >= need
                prev = st.announced;
                st.announced = dec;
                if strcmp(dec,'STRANGER')
                    st.alarm = true; alarmEvt = 'ON';
                    if ~st.visitStranger
                        st.strangerCount = st.strangerCount + 1;
                        st.visitStranger = true;
                    end
                    evs{end+1} = 'STRANGER DETECTED - ALARM';
                elseif strcmp(prev,'STRANGER')
                    st.alarm = false; alarmEvt = 'OFF';
                    evs{end+1} = sprintf('ALARM CANCELLED - IDENTIFIED %s',dec);
                elseif isempty(prev)
                    evs{end+1} = sprintf('IDENTIFIED: %s',dec);
                else
                    evs{end+1} = sprintf('IDENTITY CHANGED: %s -> %s',prev,dec);
                end
            end
        end
    end
end

function s = fmtDur(sec)
    sec = max(0,sec);
    s = sprintf('%02d:%02d:%02d',floor(sec/3600),floor(mod(sec,3600)/60),floor(mod(sec,60)));
end

function updateBars(hBar,st,nP,occupied)
    if ~isvalid(hBar), return; end
    if occupied && ~isempty(st.idHist)
        v = mean(st.idHist(:,1:nP),1);
    else
        v = zeros(1,nP);
    end
    set(hBar,'YData',v);
end

function defaultAlarm(evt)
% PC SOUND ONLY (depends on the computer's volume). This is NOT an independent
% physical alarm. To add hardware later, replace cfg.alarmFcn, e.g.
%   cfg.alarmFcn = @(evt) myRelayControl(evt);   % 'ON' | 'TICK' | 'OFF'
    if any(strcmp(evt,{'ON','TICK'}))
        beep;
    end
end

function txt = calText(M)
    txt = sprintf('P %.0f%% | ID %.0f%% | %s',M.acc,M.idAcc,M.created(1:min(11,end)));
end

function saveCalibration(M,file)
% write to a temp file first so a failed save never destroys the old calibration
    tmp = [file '.tmp.mat'];
    save(tmp,'M','-v7');
    movefile(tmp,file,'f');
end

% ---------------------------------------------------------
%  TRAINING
% ---------------------------------------------------------
function [X,XI,Y,PID,R,IT,A] = buildDataset(items,sel,valid,cfg,fl,needId)
% windows start AFTER the filter warm-up, exactly like the live loop (fst.n >= warmup + window)
    X = []; XI = []; Y = []; PID = []; R = []; IT = []; A = [];
    for k = 1:numel(items)
        d = items(k).data;
        P = prepareStream(d,fl);
        for w = (fl.warmup+1):cfg.calStep:(size(d,1)-cfg.windowSize+1)
            e = w+cfg.windowSize-1;
            seg = d(w:e,:);
            if ~windowOK(seg), continue; end
            Dw = P.D(w:e,:); Mw = P.Ms(w:e);
            X(end+1,:)   = extractFeaturesF(seg,sel,Dw,Mw,fl);          %#ok<AGROW>
            if needId
                XI(end+1,:) = extractIdFeatures(seg,valid,Dw);          %#ok<AGROW>
            end
            Y(end+1,1)   = items(k).label;                              %#ok<AGROW>
            PID(end+1,1) = items(k).pid;                                %#ok<AGROW>
            R(end+1,1)   = items(k).round;                              %#ok<AGROW>
            IT(end+1,1)  = k;                                           %#ok<AGROW>
            A(end+1,1)   = mean(Mw);                                    %#ok<AGROW>
        end
    end
end

function sel = selectSubcarriers(items,cfg,valid)
    S = []; D = []; L = [];
    for k = 1:numel(items)
        d = items(k).data;
        for w = 1:cfg.calStep:(size(d,1)-cfg.windowSize+1)
            seg = d(w:w+cfg.windowSize-1,:);
            S(end+1,:) = std(seg,0,1);                    %#ok<AGROW>
            D(end+1,:) = mean(abs(diff(seg,1,1)),1);      %#ok<AGROW>
            L(end+1,1) = items(k).label;                  %#ok<AGROW>
        end
    end
    fS = fisherScore(S,L); fS(~valid) = -Inf;
    fD = fisherScore(D,L); fD(~valid) = -Inf;
    [~,iS] = sort(fS,'descend');
    [~,iD] = sort(fD,'descend');
    sel.std  = iS(1:cfg.nSel);
    sel.diff = iD(1:cfg.nSel);
end

function [lo,hi] = wilson(k,n)
    if n <= 0, lo = 0; hi = 0; return; end
    z = 1.96; p = k/n; den = 1 + z^2/n;
    c = (p + z^2/(2*n))/den;
    h = z*sqrt(p*(1-p)/n + z^2/(4*n^2))/den;
    lo = max(0,c-h); hi = min(1,c+h);
end

function out = decisionStats(sc,known,it,cfg)
% Replays the voting rule over each recorded sequence (windows in time order).
% out.counts = share of decisions [persons... | STRANGER | IDENTIFYING]  (rows: sequences)
    nP = numel(cfg.people);
    u = unique(it)';
    out.counts = zeros(numel(u),nP+2); out.item = u;
    for q = 1:numel(u)
        idx = find(it == u(q));
        H = [sc(idx,:), double(known(idx))];
        cnt = zeros(1,numel(cfg.people)+2);   % persons..., stranger, identifying
        tot = 0;
        for k = cfg.idMinWin:numel(idx)
            a = max(1,k-cfg.idWin+1);
            [dec,~] = voteDecision(H(a:k,:),cfg);
            tot = tot + 1;
            j = find(strcmp(cfg.people,dec),1);
            if ~isempty(j), cnt(j) = cnt(j)+1;
            elseif strcmp(dec,'STRANGER'), cnt(nP+1) = cnt(nP+1)+1;
            else, cnt(nP+2) = cnt(nP+2)+1; end
        end
        out.counts(q,:) = cnt / max(tot,1);
    end
end

function M = trainAll(items,cfg)
    nP = numel(cfg.people);
    rounds = max([items.round]);
    if rounds < 3, error('At least 3 calibration rounds are needed (train / validation / test).'); end
    vaR = rounds-1; teR = rounds;            % train = 1 .. rounds-2

    % ---- usable subcarriers (zero / dead ones are removed) ----
    reg = items([items.round] >= 1);
    allD = vertcat(reg.data);
    valid = (mean(allD,1) > 0.5) & (mean(allD > 0,1) > 0.95);
    valid(1:cfg.skipFirst) = false;
    if nnz(valid) < 20, error('Too few active subcarriers (%d). Check the CSI stream.',nnz(valid)); end
    nv = nnz(valid);

    % ---- presence subcarrier selection: training rounds only ----
    selItems = items([items.round] >= 1 & [items.round] <= rounds-1);
    sel = selectSubcarriers(selItems,cfg,valid);

    % ---- filters. EVALUATION uses a reference built WITHOUT the test round; the final model uses all rounds ----
    flE = makeFilter(items,valid,cfg,rounds-1);
    [X,XI,Y,PID,R,IT,~] = buildDataset(items,sel,valid,cfg,flE,true);
    rng(42);

    %% ---- presence model (train rounds 1..R-1, test round R) ----
    pTr = R >= 1 & R <= rounds-1;  pTe = R == teR;
    tmp = TreeBagger(cfg.nTrees,X(pTr,:),Y(pTr),'Method','classification','MinLeafSize',cfg.leaf);
    pr  = str2double(string(predict(tmp,X(pTe,:))));
    M.acc  = mean(pr == Y(pTe))*100;
    M.conf = confusionmat(Y(pTe),pr,'Order',[1 2 3]);
    M.perClass = diag(M.conf) ./ max(sum(M.conf,2),1) * 100;
    flAll = makeFilter(items,valid,cfg,rounds);
    [Xf,~,Yf,~,Rf,~,Af] = buildDataset(items,sel,valid,cfg,flAll,false);   % same windows, final reference
    regRows = Rf >= 1;
    full = TreeBagger(cfg.nTrees,Xf(regRows,:),Yf(regRows),'Method','classification','MinLeafSize',cfg.leaf);
    M.presModel = compact(full);
    M.sel = sel;
    M.fl = flAll;
    M.actEmpty  = median(Af(regRows & Yf==1));      % motion index levels (graph)
    M.actMoving = median(Af(regRows & Yf==3));

    %% ---- identity: split by ROUND (windows of one round never straddle train/test) ----
    trI = PID > 0 & R >= 1 & R <= rounds-2;
    vaI = PID > 0 & R == vaR;
    teI = PID > 0 & R == teR;
    stI = PID < 0;                                   % optional stranger test (never trained on)

    % feature selection from TRAINING rows only
    [~,order] = sort(fisherScore(XI(trI,:),PID(trI)),'descend');
    idSel = order(1:min(cfg.nIdSel,numel(order)));
    XS = XI(:,idSel);

    modelA = TreeBagger(cfg.nTrees,XS(trI,:),PID(trI),'Method','classification','MinLeafSize',cfg.leaf);

    % centroids / within-person spread from TRAINING rows only
    cent = zeros(nP,numel(idSel));
    for k = 1:nP, cent(k,:) = mean(XS(trI & PID==k,:),1); end
    res = XS(trI,:) - cent(PID(trI),:);
    sdw = sqrt(mean(res.^2,1)) + 1e-6;

    % thresholds from the VALIDATION round only (never the test round)
    scV = getScores(modelA,XS(vaI,:),nP);
    thrP = zeros(1,nP);
    for k = 1:nP
        rows = find(vaI & PID==k);
        dv = arrayfun(@(i) distToCent(XS(i,:),cent(k,:),sdw), rows);
        thrP(k) = prctile(dv,cfg.thrPct) * cfg.distMargin;
    end
    [mxV,prV] = max(scV,[],2);
    okV = prV == PID(vaI);
    if any(okV)
        thrConf = min(max(prctile(mxV(okV),10),0.5),0.65);
    else
        thrConf = 0.5;
    end

    % ---- honest evaluation on the TEST round (and optional stranger test) ----
    [scT,ratT] = evalRows(modelA,XS,teI,cent,sdw,thrP,nP);
    [mxT,prT] = max(scT,[],2);
    knownT = (ratT <= 1) & (mxT >= thrConf);
    yT = PID(teI); actT = Y(teI); itT = IT(teI);

    M.idAcc = mean(prT == yT)*100;                              % who is it (ignoring the gate)
    M.idConf = confusionmat(yT,prT,'Order',1:nP);
    M.idPer  = diag(M.idConf) ./ max(sum(M.idConf,2),1) * 100;
    M.falseRejectWin = mean(~knownT)*100;                       % known person flagged unknown (window level)
    nEff = numel(yT) * cfg.calStep / cfg.windowSize;            % ~independent windows
    [lo,hi] = wilson(round(mean(prT==yT)*nEff),round(nEff));
    M.idCI = [lo hi]*100; M.nEff = nEff;
    M.idStatic = mean(prT(actT==2) == yT(actT==2))*100;
    M.idMoving = mean(prT(actT==3) == yT(actT==3))*100;
    dsT = decisionStats(scT,knownT,itT,cfg);
    M.decisionTest = dsT;

    M.strangerRejectWin = NaN; M.strangerDecision = NaN;
    if any(stI)
        [scS,ratS] = evalRows(modelA,XS,stI,cent,sdw,thrP,nP);
        [mxS,~] = max(scS,[],2);
        knownS = (ratS <= 1) & (mxS >= thrConf);
        M.strangerRejectWin = mean(~knownS)*100;
        dsS = decisionStats(scS,knownS,IT(stI),cfg);
        M.strangerDecision = mean(dsS.counts(:,nP+1))*100;
    end

    % ---- final identity model on ALL regular rounds ----
    occ = PID > 0 & R >= 1;
    fullI = TreeBagger(cfg.nTrees,XS(occ,:),PID(occ),'Method','classification','MinLeafSize',cfg.leaf);
    M.idModel = compact(fullI);
    for k = 1:nP, cent(k,:) = mean(XS(occ & PID==k,:),1); end
    M.idSel = idSel; M.cent = cent; M.sdw = sdw; M.thrP = thrP; M.thrConf = thrConf;
    M.valid = valid;
    grp = featureGroups(nv);
    M.groupsSelected = accumarray(grp(idSel)',1,[6 1])';   % profile / std / diff / rhythm / std(f) / diff(f)
    M.people = cfg.people; M.sig = cfg.sig;
    M.created = datestr(now,'yyyy-mm-dd HH:MM');
end

function [sc,rat] = evalRows(model,XS,mask,cent,sdw,thrP,nP)
    sc = getScores(model,XS(mask,:),nP);
    idx = find(mask);
    rat = zeros(numel(idx),1);
    for i = 1:numel(idx)
        rat(i) = nearestRatio(XS(idx(i),:),cent,sdw,thrP);
    end
end

function printReport(M,cfg)
    nP = numel(cfg.people);
    fprintf('\n================ CALIBRATION REPORT (test round only) ================\n');
    fprintf('Active subcarriers: %d / 64\n',nnz(M.valid));
    fprintf('Presence accuracy: %.1f %%\n',M.acc); disp(M.conf);
    fprintf('Identity accuracy (window level): %.1f %%  (95%% CI %.0f-%.0f %%, ~%.0f independent windows)\n', ...
        M.idAcc,M.idCI(1),M.idCI(2),M.nEff);
    fprintf('   static windows: %.1f %% | moving windows: %.1f %%\n',M.idStatic,M.idMoving);
    disp(M.idConf);
    fprintf('Known person flagged "unknown" (window level): %.1f %%\n',M.falseRejectWin);
    fprintf('Decision level (voting replayed on the test round):\n');
    fprintf('   rows = recorded sequences | cols = [%s | STRANGER | IDENTIFYING]\n',strjoin(cfg.people,' '));
    disp(round(M.decisionTest.counts*100));
    if isnan(M.strangerRejectWin)
        fprintf('Stranger rejection: NOT TESTED (set cfg.strangerTest = true and record a 3rd person).\n');
    else
        fprintf('Stranger test (3rd person, never trained on): %.1f %% of windows rejected, %.1f %% of decisions = STRANGER\n', ...
            M.strangerRejectWin,M.strangerDecision);
    end
    fprintf('Identity features used (profile/std/diff/rhythm/std-filtered/diff-filtered): %s\n',mat2str(M.groupsSelected));
    fprintf('Motion filter: EMPTY motion index %.2f +- %.2f -> calibrated threshold %.2f | EMPTY level (median) %.2f | MOVING level (median) %.2f\n', ...
        M.fl.motionMean,M.fl.motionStd,M.fl.thr,M.actEmpty,M.actMoving);
    fprintf('Distance limits per person: %s | score limit %.2f\n',mat2str(M.thrP,3),M.thrConf);
    fprintf('======================================================================\n');
end

% ---------------------------------------------------------
%  CALIBRATION UI
% ---------------------------------------------------------
function M = calibrateSystem(s,fig,ui,cfg)
% Every phase: instruction screen -> ENTER -> get-ready countdown -> recording.
% R on a screen discards the previous phase so it can be recorded again.
    nP = numel(cfg.people);
    rounds = max(cfg.calRounds,3);
    cleanup = onCleanup(@() calUiOff(fig,ui)); %#ok<NASGU>
    calUiOn(fig,ui);

    % order inside every round: EMPTY, P1 STATIC, P1 MOVING, P2 STATIC, P2 MOVING, ...
    ph = struct('label',{},'pid',{},'name',{},'kind',{});
    ph(end+1) = struct('label',1,'pid',0,'name','','kind','EMPTY');
    for p = 1:nP
        ph(end+1) = struct('label',2,'pid',p,'name',cfg.people{p},'kind','STATIC'); %#ok<AGROW>
        ph(end+1) = struct('label',3,'pid',p,'name',cfg.people{p},'kind','MOVING'); %#ok<AGROW>
    end
    nPh = numel(ph);
    phS = struct('label',{},'pid',{},'name',{},'kind',{});      % optional unknown person
    seq = struct('round',{},'c',{},'stranger',{});
    for r = 1:rounds
        for c = 1:nPh
            seq(end+1) = struct('round',r,'c',c,'stranger',false); %#ok<AGROW>
        end
    end
    if cfg.strangerTest      % used ONLY to measure rejection, never for training
        phS(1) = struct('label',2,'pid',-1,'name','STRANGER (not registered)','kind','STATIC');
        phS(2) = struct('label',3,'pid',-1,'name','STRANGER (not registered)','kind','MOVING');
        for c = 1:2
            seq(end+1) = struct('round',0,'c',c,'stranger',true); %#ok<AGROW>
        end
    end
    nSeq = numel(seq);
    need = cfg.flt.warmup + 3*cfg.windowSize;     % usable frames a phase must provide

    items = struct('label',{},'pid',{},'data',{},'round',{});
    meta  = struct('fps',{},'bad',{},'motion',{},'round',{},'pid',{},'kind',{});
    k = 1; note = ''; fails = 0;
    while true
        isFinal = k > nSeq;
        if isFinal
            showFinalScreen(ui,cfg,note,calibrationWarnings(meta,cfg));
            prompt = 'ENTER = train the models   |   R = redo the last phase   |   ESC = cancel';
        else
            if seq(k).stranger, p = phS(seq(k).c); else, p = ph(seq(k).c); end
            showPhaseScreen(ui,cfg,p,seq(k),rounds,nPh,note,k,nSeq);
            prompt = 'Press ENTER (or click START) to begin';
            if k > 1, prompt = [prompt '   |   R = redo the previous phase']; end
            prompt = [prompt '   |   ESC = cancel'];
        end

        if cfg.enterToStart
            key = waitKey(fig,ui,s,prompt,k > 1);
            if strcmp(key,'esc'), error('Calibration cancelled by the user (ESC).'); end
        else
            key = 'enter';
            if isFinal, pause(3); end
        end

        if strcmp(key,'r')
            if k > 1
                items(end) = []; meta(end) = []; k = k - 1;
                note = 'Previous phase discarded - it will be recorded again.';
            end
            continue;
        end
        if isFinal, break; end

        [fr,info] = recordPhase(s,fig,ui,cfg,p);
        if size(fr,1) < need
            fails = fails + 1;
            note = sprintf('Only %d usable frames (need %d, %.1f fps). NOT saved - check the stream and repeat this phase.', ...
                size(fr,1),need,info.fps);
            if ~cfg.enterToStart && fails >= 3
                error('Phase failed 3 times (%d frames, %.1f fps). Check the ESP32 stream.',size(fr,1),info.fps);
            end
            continue;
        end
        fails = 0;
        rr = seq(k).round; if seq(k).stranger, rr = -1; end
        items(end+1) = struct('label',p.label,'pid',p.pid,'data',fr,'round',rr); %#ok<AGROW>
        mo = phaseMotion(fr,cfg);
        meta(end+1) = struct('fps',info.fps,'bad',info.bad,'motion',mo,'round',rr,'pid',p.pid,'kind',p.kind); %#ok<AGROW>
        note = sprintf('Saved: %s %s - %d frames, %.0f fps, %d bad lines, motion index %.2f', ...
            p.kind,p.name,size(fr,1),info.fps,info.bad,mo);
        k = k + 1;
    end

    % keep the raw recordings: if training fails (toolbox, too little data ...) nothing has to be re-recorded
    try
        people = cfg.people; created = datestr(now,'yyyy-mm-dd HH:MM'); %#ok<NASGU>
        save(cfg.rawFile,'items','meta','people','created','-v7');
        fprintf('Raw recordings saved to %s\n',cfg.rawFile);
    catch ME
        fprintf('[warn] could not save the raw recordings: %s\n',ME.message);
    end

    set(ui.title,'String','TRAINING MODELS...','ForegroundColor',cfg.cyan);
    set(ui.instr,'String',{'Filters + presence model + identity model + rejection limits';'(this can take a minute)'},'ForegroundColor','w');
    set(ui.timer,'String','');
    set(ui.bar,'XData',[0 1 1 0]);
    drawnow;

    M = trainAll(items,cfg);

    set(ui.title,'String','CALIBRATION COMPLETE (test round)','ForegroundColor',cfg.green);
    set(ui.instr,'String',{sprintf('Presence %.1f %%   |   Identity %.1f %%',M.acc,M.idAcc), ...
        sprintf('Known flagged unknown: %.1f %% of windows',M.falseRejectWin), ...
        sprintf('Motion threshold %.2f (EMPTY %.2f)',M.fl.thr,M.fl.motionMean)},'ForegroundColor',cfg.green);
    txt = '';
    for p = 1:numel(M.idPer), txt = [txt sprintf('%s %.0f %%   ',cfg.people{p},M.idPer(p))]; end %#ok<AGROW>
    set(ui.timer,'String',txt);
    drawnow;
    printReport(M,cfg);
    if cfg.enterToStart
        waitKey(fig,ui,s,[txt '   |   press ENTER to close'],false);
    else
        pause(4);
    end
end

function calUiOn(fig,ui)
    set(ui.panel,'Visible','on'); uistack(ui.panel,'top');
    setappdata(fig,'calMode',true); setappdata(fig,'key','');
    b = getappdata(fig,'mainButtons');                 % Enter must not trigger RECALIBRATE / RESET
    if ~isempty(b), set(b(ishandle(b)),'Enable','off'); end
end

function calUiOff(fig,ui)
    if ~ishandle(fig), return; end
    setappdata(fig,'calMode',false); setappdata(fig,'key','');
    set(ui.btnGo,'Visible','off'); set(ui.btnRedo,'Visible','off');
    set(ui.panel,'Visible','off');
    b = getappdata(fig,'mainButtons');
    if ~isempty(b), set(b(ishandle(b)),'Enable','on'); end
end

function d = recDuration(cfg,p)
    d = cfg.calDuration;
    if strcmp(p.kind,'EMPTY'), d = cfg.calDuration * cfg.emptyFactor; end
end

function g = readySeconds(cfg,p)
    g = cfg.getReady;
    if strcmp(p.kind,'EMPTY'), g = cfg.getReadyEmpty; end
end

function showPhaseScreen(ui,cfg,p,sq,rounds,nPh,note,k,nSeq)
    if sq.stranger
        ttl = sprintf('STRANGER TEST  (not used for training)   (phase %d of %d)',k,nSeq);
        pos = 'any position'; mv = 'any walk';
    else
        ttl = sprintf('CALIBRATION   ROUND %d/%d   STEP %d/%d   (phase %d of %d)',sq.round,rounds,sq.c,nPh,k,nSeq);
        pos = cfg.positions{mod(sq.round-1,numel(cfg.positions))+1};
        mv  = cfg.moveStyles{mod(sq.round-1,numel(cfg.moveStyles))+1};
    end
    switch p.kind
        case 'EMPTY',  l1 = 'KEEP THE AREA EMPTY';        l2 = 'everybody leaves the room (phones/bags too)'; l3 = '';
        case 'STATIC', l1 = [p.name ':  STAND STILL'];    l2 = ['Position: ' pos];  l3 = 'nobody else in the room';
        otherwise,     l1 = [p.name ':  MOVE NATURALLY']; l2 = ['Style: ' mv];     l3 = 'nobody else in the room';
    end
    lines = {l1; l2; l3; sprintf('ENTER -> %d s to get ready -> %.0f s recording',readySeconds(cfg,p),recDuration(cfg,p))};
    if ~isempty(note), lines{end+1} = note; end
    set(ui.title,'String',ttl,'ForegroundColor',cfg.cyan);
    set(ui.instr,'String',lines,'ForegroundColor',cfg.classColor(p.label,:));
    set(ui.bar,'XData',[0 0 0 0],'FaceColor',cfg.classColor(p.label,:));
end

function showFinalScreen(ui,cfg,note,warn)
    lines = {note};
    if isempty(warn)
        lines{end+1} = 'Recording check: no warnings.';
    else
        for i = 1:min(4,numel(warn)), lines{end+1} = ['!! ' warn{i}]; end %#ok<AGROW>
        for i = 1:numel(warn), fprintf('[calibration check] %s\n',warn{i}); end
    end
    set(ui.title,'String','ALL PHASES RECORDED','ForegroundColor',cfg.green);
    set(ui.instr,'String',lines,'ForegroundColor','w');
    set(ui.bar,'XData',[0 1 1 0],'FaceColor',cfg.green);
end

function key = waitKey(fig,ui,s,prompt,canRedo)
% waits for ENTER ('enter'), R ('r') or ESC ('esc'); keeps draining the serial port so nothing piles up
    setappdata(fig,'key','');
    set(ui.timer,'String',prompt);
    set(ui.btnGo,'Visible','on');
    if canRedo, set(ui.btnRedo,'Visible','on'); else, set(ui.btnRedo,'Visible','off'); end
    figure(fig);                                    % give the window the keyboard focus
    tF = tic; nF = 0;
    while true
        if ~ishandle(fig), error('GUI closed'); end
        [nf,~,~] = readAvailable(s);
        nF = nF + size(nf,1);
        kk = getappdata(fig,'key');
        if ~isempty(kk)
            if any(strcmpi(kk,{'return','enter'}))
                key = 'enter'; break;
            elseif strcmpi(kk,'r') && canRedo
                key = 'r'; break;
            elseif strcmpi(kk,'escape')
                key = 'esc'; break;
            else
                setappdata(fig,'key','');
            end
        end
        if toc(tF) >= 1
            set(ui.timer,'String',sprintf('%s   |   stream: %d frames/s',prompt,round(nF/toc(tF))));
            nF = 0; tF = tic;
        end
        drawnow limitrate; pause(0.03);
    end
    setappdata(fig,'key','');
    set(ui.btnGo,'Visible','off'); set(ui.btnRedo,'Visible','off');
end

function checkAbort(fig)
% ESC during a countdown / recording cancels the whole calibration (other keys are ignored here)
    if strcmpi(getappdata(fig,'key'),'escape')
        error('Calibration cancelled by the user (ESC).');
    end
end

function [fr,info] = recordPhase(s,fig,ui,cfg,p)
    dur = recDuration(cfg,p); gr = readySeconds(cfg,p);
    col = cfg.classColor(p.label,:);
    set(ui.bar,'XData',[0 0 0 0],'FaceColor',col);

    t0 = tic;                                       % person gets into position, data is thrown away
    while toc(t0) < gr
        if ~ishandle(fig), error('GUI closed'); end
        checkAbort(fig);
        readAvailable(s);
        set(ui.timer,'String',sprintf('Get ready...  %d   |   ESC = cancel',ceil(gr-toc(t0))));
        drawnow limitrate; pause(0.05);
    end
    flushSerial(s); beep;

    fr = zeros(0,64); bad = 0;
    t0 = tic;
    while toc(t0) < dur
        if ~ishandle(fig), error('GUI closed'); end
        checkAbort(fig);
        [nf,nb,ri] = readAvailable(s);
        fr = [fr; nf]; bad = bad + nb; %#ok<AGROW>
        if ri.nOut > 0
            fprintf('  [warn] CSI line rejected, value(s) above %d: %s\n',csiAmpMax(),ri.outSamples{1});
        end
        pr = min(toc(t0)/dur,1);
        set(ui.bar,'XData',[0 pr pr 0]);
        set(ui.timer,'String',sprintf('RECORDING   %d s left   |   %d frames   |   %d bad lines', ...
            ceil(dur-toc(t0)),size(fr,1),bad));
        drawnow limitrate; pause(0.005);
    end
    el = max(toc(t0),1e-3);
    beep;                                           % recording finished
    info.fps = size(fr,1)/el; info.bad = bad;

    n1 = round(cfg.trimStartSec*info.fps);          % drop the settling / leaving moments
    n2 = round(cfg.trimEndSec*info.fps);
    if size(fr,1) > n1 + n2 + 1
        fr = fr(n1+1:end-n2,:);
    end
end

function m = phaseMotion(fr,cfg)
% mean filtered motion index of a recording (quick sanity number shown to the operator)
    v = (mean(fr,1) > 0.5) & (mean(fr > 0,1) > 0.95);
    v(1:cfg.skipFirst) = false;
    m = NaN;
    if nnz(v) < 10 || size(fr,1) < cfg.flt.warmup + 2, return; end
    fl0 = struct('valid',v,'nv',nnz(v),'alpha',cfg.flt.alpha,'smooth',cfg.flt.smooth);
    P = prepareStream(fr,fl0);
    m = mean(P.Ms(cfg.flt.warmup+1:end));
end

function w = calibrationWarnings(meta,cfg)
% informational only: things that usually mean a recording went wrong
    w = {};
    if isempty(meta), return; end
    nP = numel(cfg.people);
    for i = 1:numel(meta)
        if meta(i).fps < 10
            w{end+1} = sprintf('Low frame rate (%.1f fps): round %d %s.',meta(i).fps,meta(i).round,meta(i).kind); %#ok<AGROW>
        end
    end
    rr = unique([meta([meta.round] >= 1).round]);
    for r = rr
        iE = ([meta.round] == r) & strcmp({meta.kind},'EMPTY');
        mE = [meta(iE).motion];
        mAll = [];
        for p = 1:nP
            iS = ([meta.round] == r) & ([meta.pid] == p) & strcmp({meta.kind},'STATIC');
            iM = ([meta.round] == r) & ([meta.pid] == p) & strcmp({meta.kind},'MOVING');
            mS = [meta(iS).motion]; mM = [meta(iM).motion];
            if ~isempty(mM), mAll(end+1) = mM(1); end %#ok<AGROW>
            if ~isempty(mM) && ~isempty(mS) && ~isempty(mE) && mM(1) < 1.5*max(mS(1),mE(1))
                w{end+1} = sprintf('Round %d: %s MOVING is not clearly stronger than STATIC/EMPTY - did the person really move?', ...
                    r,cfg.people{p}); %#ok<AGROW>
            end
        end
        if ~isempty(mE) && ~isempty(mAll) && mE(1) > 0.7*min(mAll)
            w{end+1} = sprintf('Round %d: EMPTY motion is high - was someone in the room?',r); %#ok<AGROW>
        end
    end
end

% ---------------------------------------------------------
%  SELF-TEST OF THE DECISION LOGIC (no hardware, no models)
% ---------------------------------------------------------
function runFilterSelfTest(cfg)
% pure checks of the filter chain (no hardware, no models)
    rng(11);
    ok = 0; n = 0;
    fprintf('\n=========== FILTER SELF TEST ===========\n');
    valid = true(1,64); valid([1 2 29:38]) = false; nv = nnz(valid);
    base = 60 + 20*sin((1:64)/6); base(~valid) = 0;
    fl = struct('valid',valid,'nv',nv,'alpha',cfg.flt.alpha,'smooth',cfg.flt.smooth,'warmup',cfg.flt.warmup);

    % 1) offline stream == frame-by-frame (live) processing
    fr = max(0,round(repmat(base,300,1) + 2*randn(300,64)));
    P = prepareStream(fr,fl);
    st = initFilter(fl); D2 = zeros(300,nv); M2 = zeros(300,1);
    for t = 1:300, [st,d,m] = filterStep(st,fr(t,:),fl); D2(t,:) = d; M2(t) = m; end
    [ok,n] = chk(ok,n,'offline stream equals live frame-by-frame filtering',isequal(P.D,D2) && isequal(P.Ms,M2));

    % 2) moving baseline: a constant offset is absorbed, a change causes a transient
    fr2 = repmat(base,500,1); fr2(151:end,valid) = fr2(151:end,valid) + 10;
    P2 = prepareStream(fr2,fl);
    [ok,n] = chk(ok,n,'step change gives a large transient delta',mean(abs(P2.D(151,:))) > 8);
    [ok,n] = chk(ok,n,'static offset is absorbed by the moving baseline (< 0.1)',mean(abs(P2.D(450,:))) < 0.1);

    % 3) motion index: moving >> still
    still = max(0,round(repmat(base,400,1) + 1*randn(400,64)));
    mov   = max(0,round(repmat(base,400,1) + 1*randn(400,64) + 8*repmat(sin((1:400)'/3),1,64).*randn(1,64)));
    Ps = prepareStream(still,fl); Pm = prepareStream(mov,fl);
    [ok,n] = chk(ok,n,'motion index: moving > 3 x still',mean(Pm.Ms(50:end)) > 3*mean(Ps.Ms(50:end)));

    % 4) makeFilter from synthetic EMPTY recordings
    items = struct('label',{},'pid',{},'data',{},'round',{});
    for r = 1:3
        items(end+1) = struct('label',1,'pid',0,'data',max(0,round(repmat(base,500,1)+1*randn(500,64))),'round',r); %#ok<AGROW>
    end
    c2 = cfg; c2.flt.warmup = 30;
    flm = makeFilter(items,valid,c2,3);
    [ok,n] = chk(ok,n,'makeFilter: thr >= minThr, refDev0 > 0, refShape mean = 1', ...
        flm.thr >= cfg.flt.minThr && flm.refDev0 > 0 && abs(mean(flm.refShape)-1) < 1e-9);
    [ok,n] = chk(ok,n,'threshold rule = max(minThr, mean + k*std)', ...
        abs(flm.thr - max(cfg.flt.minThr,flm.motionMean + cfg.flt.thrK*flm.motionStd)) < 1e-12);

    % 5) features: length, finite, moving window above threshold, static shape change visible
    sel.std = 3:10; sel.diff = 11:18;
    e0 = 100; w = 101:200;
    Pe = prepareStream(items(1).data,flm);
    fE = extractFeaturesF(items(1).data(w,:),sel,Pe.D(w,:),Pe.Ms(w),flm);
    Pm2 = prepareStream(mov,flm);
    fM = extractFeaturesF(mov(w+100,:),sel,Pm2.D(w+100,:),Pm2.Ms(w+100),flm);
    [ok,n] = chk(ok,n,'presence feature vector = 2*nSel + 5 + 6 values, all finite', ...
        numel(fE) == 2*numel(sel.std)+5+6 && all(isfinite(fE)) && all(isfinite(fM)));
    [ok,n] = chk(ok,n,'motion/threshold ratio: moving window > 1, empty window < 1.5',fM(end-4) > 1 && fE(end-4) < 1.5);
    stat = items(1).data(w,:); stat(:,valid) = stat(:,valid) .* repmat(1 + 0.15*sin((1:nv)/3),numel(w),1);
    [ok,n] = chk(ok,n,'static deviation index: altered profile >> empty window',shapeDev(stat,flm)/flm.refDev0 > 3 && fE(end) < 3);
    xi = extractIdFeatures(items(1).data(w,:),valid,Pe.D(w,:));
    [ok,n] = chk(ok,n,'identity feature vector = 5*nv + 20, all finite',numel(xi) == 5*nv+20 && all(isfinite(xi)) && numel(featureGroups(nv)) == numel(xi));

    % 6) phase sanity numbers and warnings
    [ok,n] = chk(ok,n,'phaseMotion: moving > still',phaseMotion(mov,setfield(cfg,'skipFirst',0)) > phaseMotion(still,setfield(cfg,'skipFirst',0)));
    meta = struct('fps',{25,25,25},'bad',{0,0,0},'motion',{1.0,1.1,1.2},'round',{1,1,1},'pid',{0,1,1},'kind',{'EMPTY','STATIC','MOVING'});
    w1 = calibrationWarnings(meta,cfg);
    meta(3).motion = 4;
    w2 = calibrationWarnings(meta,cfg);
    [ok,n] = chk(ok,n,'warning when MOVING is not stronger than STATIC, none when it is',~isempty(w1) && isempty(w2));
    meta(1).motion = 5;
    [ok,n] = chk(ok,n,'warning when EMPTY motion is as high as MOVING',~isempty(calibrationWarnings(meta,cfg)));
    fprintf('%d / %d filter checks passed.\n',ok,n);
end

function [ok,n] = chk(ok,n,name,cond)
    n = n + 1; ok = ok + double(cond);
    fprintf('%-66s %s\n',name,ifelse(cond,'PASS','FAIL'));
end

function runLogicSelfTest(cfg)
    rng(7);
    nP = numel(cfg.people);
    A = [0.85 0.15]; B = [0.15 0.85]; Sx = [0.55 0.45];
    mk  = @(cls,sc,known) struct('cls',cls,'sc',sc,'known',known);
    emp = @(n) repmat({mk(1,[0 0],false)},1,n);
    per = @(sc,n,cls,pLeak) arrayfun(@(~) mk(cls,sc+0.05*randn(1,2),rand>pLeak),1:n,'UniformOutput',false);
    str = @(n,pLeak) arrayfun(@(~) mk(2,Sx,rand<pLeak),1:n,'UniformOutput',false);
    cat1 = @(varargin) [varargin{:}];

    T = {};
    T(end+1,:) = {'1 empty room', emp(40), @(r) r.entries==0 && r.strangers==0 && ~r.alarmEver};
    T(end+1,:) = {'2-3 AHMED enters, leaves', cat1(emp(10),per(A,40,2,0.05),emp(10)), ...
        @(r) r.entries==1 && r.has('IDENTIFIED: AHMED') && r.has('PERSON EXITED - AHMED') && ~r.alarmEver};
    T(end+1,:) = {'4-5 MOHAMED enters, leaves', cat1(emp(10),per(B,40,3,0.05),emp(10)), ...
        @(r) r.entries==1 && r.has('IDENTIFIED: MOHAMED') && r.has('PERSON EXITED - MOHAMED') && ~r.alarmEver};
    T(end+1,:) = {'6 stranger enters', cat1(emp(10),str(40,0.10),emp(10)), ...
        @(r) r.strangers==1 && r.count('STRANGER DETECTED')==1 && r.alarmOn==1 && r.alarmOff==1 && ~r.has('IDENTIFIED')};
    T(end+1,:) = {'7 AHMED, 25% windows fail the gate', cat1(emp(10),per(A,60,3,0.25),emp(10)), ...
        @(r) r.strangers==0 && ~r.alarmEver && r.has('IDENTIFIED: AHMED')};
    T(end+1,:) = {'8 MOHAMED, 30% windows fail the gate', cat1(emp(10),per(B,60,2,0.30),emp(10)), ...
        @(r) r.strangers==0 && ~r.alarmEver && r.has('IDENTIFIED: MOHAMED')};
    T(end+1,:) = {'9a AHMED out, stranger in', cat1(emp(10),per(A,40,2,0.05),emp(12),str(40,0.10),emp(10)), ...
        @(r) r.entries==2 && r.strangers==1 && r.has('IDENTIFIED: AHMED') && r.count('STRANGER DETECTED')==1};
    T(end+1,:) = {'9b stranger out, MOHAMED in (alarm must not carry over)', cat1(emp(10),str(40,0.10),emp(12),per(B,40,3,0.05),emp(10)), ...
        @(r) r.entries==2 && r.strangers==1 && r.has('IDENTIFIED: MOHAMED') && r.alarmOn==1 && r.alarmOff==1};
    T(end+1,:) = {'extra: 2 bad windows in a row, no alarm', cat1(emp(8),per(A,30,2,0),str(2,0),per(A,30,2,0),emp(10)), ...
        @(r) ~r.alarmEver && r.strangers==0};
    T(end+1,:) = {'extra: 2 EMPTY blips do not count as exit/re-entry', cat1(emp(8),per(A,25,2,0),emp(2),per(A,25,2,0),emp(10)), ...
        @(r) r.entries==1 && r.count('PERSON EXITED')==1};
    T(end+1,:) = {'extra: early wrong gate then stable AHMED -> alarm is revoked', ...
        cat1(emp(8),str(14,0),per(A,40,2,0),emp(10)), ...
        @(r) r.has('STRANGER DETECTED') && r.has('ALARM CANCELLED - IDENTIFIED AHMED') && r.alarmOn==1 && r.alarmOff>=1 && r.strangers==1};

    fprintf('\n=========== DECISION-LOGIC SELF TEST (synthetic window outputs) ===========\n');
    nPass = 0;
    for i = 1:size(T,1)
        r = runSeq(cfg,T{i,2},nP);
        ok = T{i,3}(r);
        nPass = nPass + ok;
        fprintf('%-62s %s\n',T{i,1},ifelse(ok,'PASS','FAIL'));
        if ~ok, cellfun(@(e) fprintf('      %s\n',e),r.evs); end
    end
    % calibration-file compatibility check
    f = [tempname '.mat'];
    M.sig = cfg.sig; M.created = 'test';
    saveCalibration(M,f);
    S = load(f); delete(f);
    ok1 = isequal(S.M.sig,cfg.sig);
    c2 = cfg.sig; c2.people = {'AHMED','OMAR'};
    ok2 = ~isequal(S.M.sig,c2);
    c3 = cfg.sig; c3.windowSize = 50;
    ok3 = ~isequal(S.M.sig,c3);
    fprintf('%-62s %s\n','10 saved calibration reloads / mismatching one is refused',ifelse(ok1&&ok2&&ok3,'PASS','FAIL'));
    nPass = nPass + (ok1&&ok2&&ok3);
    fprintf('%d / %d checks passed.  (Logic only - NOT a measure of real accuracy.)\n',nPass,size(T,1)+1);
end

function r = runSeq(cfg,seq,nP)
    st = initLogic(nP);
    r.evs = {}; r.alarmOn = 0; r.alarmOff = 0; t = 0;
    for i = 1:numel(seq)
        t = t + 0.4;
        [st,evs,ae] = logicStep(st,cfg,seq{i},t);
        r.evs = [r.evs evs];
        if strcmp(ae,'ON'), r.alarmOn = r.alarmOn+1; end
        if strcmp(ae,'OFF'), r.alarmOff = r.alarmOff+1; end
    end
    r.entries = st.entryCount; r.strangers = st.strangerCount;
    r.alarmEver = r.alarmOn > 0;
    r.has   = @(txt) any(cellfun(@(e) ~isempty(strfind(e,txt)),r.evs)); %#ok<STREMP>
    r.count = @(txt) sum(cellfun(@(e) ~isempty(strfind(e,txt)),r.evs)); %#ok<STREMP>
end

function out = ifelse(c,a,b)
    if c, out = a; else, out = b; end
end

% ---------------------------------------------------------
%  3D PERSON + EVENT LOG
% ---------------------------------------------------------
function P = createPerson(ax)
    c = [1 0.3 0.2];
    P.head  = plot3(ax,5,0,2.15,'o','MarkerSize',12,'MarkerFaceColor',c,'MarkerEdgeColor','w','LineWidth',1.5,'Visible','off');
    P.body  = plot3(ax,[5 5],[0 0],[2 1.4],'Color',c,'LineWidth',4,'Visible','off');
    P.arms  = plot3(ax,[4.65 5.35],[0 0],[1.8 1.8],'Color',c,'LineWidth',3,'Visible','off');
    P.legL  = plot3(ax,[5 4.8],[0 0],[1.4 0.85],'Color',c,'LineWidth',3,'Visible','off');
    P.legR  = plot3(ax,[5 5.2],[0 0],[1.4 0.85],'Color',c,'LineWidth',3,'Visible','off');
    P.label = text(ax,5,0,2.5,'HUMAN','Color','w','FontSize',10,'FontWeight','bold', ...
        'HorizontalAlignment','center','Visible','off');
end

function drawPerson(P,px,py,pz,col,lbl,swing)
    lL = -0.15 + swing;  lR = 0.15 - swing;
    set(P.head,'XData',px,'YData',py,'ZData',pz+0.65,'MarkerFaceColor',col,'Visible','on');
    set(P.body,'XData',[px px],'YData',[py py],'ZData',[pz+0.5 pz-0.1],'Color',col,'Visible','on');
    set(P.arms,'XData',[px-0.35 px+0.35],'YData',[py-swing/2 py+swing/2],'ZData',[pz+0.3 pz+0.3],'Color',col,'Visible','on');
    set(P.legL,'XData',[px px+lL],'YData',[py py],'ZData',[pz-0.1 pz-0.65],'Color',col,'Visible','on');
    set(P.legR,'XData',[px px+lR],'YData',[py py],'ZData',[pz-0.1 pz-0.65],'Color',col,'Visible','on');
    set(P.label,'Position',[px py pz+1],'String',lbl,'Visible','on');
end

function hidePerson(P)
    set([P.head P.body P.arms P.legL P.legR P.label],'Visible','off');
end

function addEvent(fig,message)
    if ~ishandle(fig), return; end
    h = getappdata(fig,'eventList');
    if isempty(h) || ~isvalid(h), return; end
    newLine = [datestr(now,'HH:MM:SS') ' | ' message];
    old = get(h,'String');
    if ischar(old), old = cellstr(old); end
    items = [{newLine}; old(:)];
    if numel(items) > 50, items = items(1:50); end
    set(h,'String',items,'Value',1);
end
