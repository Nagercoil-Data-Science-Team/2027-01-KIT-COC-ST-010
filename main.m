%% STEP 3: DATA PREPROCESSING
% Research: Off-grid Agrivoltaic-BESS-PEM Hydrogen System
% Input : Synthetic_Agrivoltaic_Dataset.mat (from the generation script)
% Output: Clean_Data  -> original units, use for PHYSICAL SIMULATION
%         Norm_Data   -> 0 to 1, use ONLY inside the OPTIMIZER / ML
%         Scaling     -> min and max values for inverse normalization
% Requires MATLAB R2016b or later (local functions in scripts)

%% 1. SETTINGS
% true = add artificial faults to TEST the cleaning logic.
% Keep false for the actual research results.
INJECT_TEST_FAULTS = false;

scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');
inputFile = fullfile(datasetFolder,'Synthetic_Agrivoltaic_Dataset.mat');
assert(isfile(inputFile),'Dataset not found. Run the generation script first.');

S = load(inputFile);
Raw = S.Hourly_Data;
latitude = S.latitude;

if INJECT_TEST_FAULTS
    rng(7);
    idx = randperm(height(Raw),60);
    Raw.GHI_W_m2(idx(1:10)) = NaN;
    Raw.Ambient_Temperature_C(idx(11:20)) = 80;
    Raw.Agricultural_Load_kW(idx(21:30)) = -5;
    Raw.Agricultural_Load_kW(idx(31:40)) = 15;
    Raw.Timestamp(idx(41:45)) = Raw.Timestamp(idx(41:45)) + minutes(7);
    Raw = [Raw; Raw(idx(46:50),:)];              % duplicate rows
    Raw(idx(51:60),:) = [];                      % missing rows
    outName = 'Preprocessed_TEST';
else
    outName = 'Preprocessed_Data';
end

%% 2. HOURLY TIMESTAMP ALIGNMENT
fullTime = (datetime(2025,1,1,0,0,0):hours(1):datetime(2025,12,31,23,0,0))';
N = numel(fullTime);

% Round each reading to the nearest hour
rawTime = dateshift(Raw.Timestamp + minutes(30),'start','hour');
[inRange,loc] = ismember(rawTime,fullTime);

offGridCount   = sum(Raw.Timestamp ~= rawTime);
outsideCount   = sum(~inRange);
duplicateCount = sum(inRange) - numel(unique(loc(inRange)));
missingRows    = N - numel(unique(loc(inRange)));

%% 3. INVALID VALUE CHECK (PHYSICAL LIMITS)
vars = {'GHI_W_m2','Ambient_Temperature_C','Cloud_Factor', ...
        'Agricultural_Load_kW','Hydrogen_Demand_kg_per_hour'};
lowerLimit = [0,    10, 0,  0, 0];
upperLimit = [1200, 50, 1, 20, 1];   % edit to suit your site and farm
nVar = numel(vars);

missingCount = zeros(nVar,1);
invalidCount = zeros(nVar,1);
outlierCount = zeros(nVar,1);

Clean = table(fullTime,'VariableNames',{'Timestamp'});

for v = 1:nVar
    x = Raw.(vars{v});
    missingCount(v) = sum(isnan(x)) + missingRows;

    bad = ~isnan(x) & (x < lowerLimit(v) | x > upperLimit(v));
    invalidCount(v) = sum(bad);
    x(bad) = NaN;

    % Place on the common timeline; duplicate hours are averaged
    ok = inRange & ~isnan(x);
    Clean.(vars{v}) = accumarray(loc(ok),x(ok),[N 1],@mean,NaN);
end

Clean.Day_Of_Year = day(fullTime,'dayofyear');
Clean.Hour = hour(fullTime);
Clean.Month = month(fullTime);

%% 4. SOLAR GEOMETRY CHECK
decl = deg2rad(23.45).*sin(deg2rad(360.*(284+Clean.Day_Of_Year)./365));
hourAngle = deg2rad(15.*(Clean.Hour-12));
cosZenith = sind(latitude).*sin(decl) + cosd(latitude).*cos(decl).*cos(hourAngle);
clearSkyGHI = 1000.*max(cosZenith,0).^1.15;
isNight = cosZenith <= 0;

nightError = isNight & Clean.GHI_W_m2 > 5;
aboveClearSky = ~isNight & Clean.GHI_W_m2 > 1.10.*clearSkyGHI + 50;
invalidCount(1) = invalidCount(1) + sum(nightError) + sum(aboveClearSky);
Clean.GHI_W_m2(aboveClearSky) = NaN;
Clean.GHI_W_m2(isNight) = 0;

%% 5. OUTLIER CHECK (TEMPERATURE AND LOAD)
% Each value is compared with the SAME HOUR of nearby days, so normal
% irrigation peaks are not treated as outliers.
% GHI is not checked statistically because cloudy days are real events.
for v = [2 4]
    x = Clean.(vars{v});
    reference = sameHourMedian(x,Clean.Hour,15);
    residual = x - reference;
    sigma = 1.4826*median(abs(residual),'omitnan');
    isOut = abs(residual) > 5*sigma;
    outlierCount(v) = sum(isOut);
    x(isOut) = NaN;
    Clean.(vars{v}) = x;
end

%% 6. MISSING VALUE HANDLING
% Gap of 3 hours or less : linear interpolation
% Longer gap             : median of the same hour in nearby days
% Hydrogen demand        : always same hour (it is a fixed schedule)
for v = 1:nVar
    x = Clean.(vars{v});
    if v ~= 5
        x = fillShortGaps(x,3);
    end
    reference = sameHourMedian(x,Clean.Hour,15);
    gap = isnan(x);
    x(gap) = reference(gap);

    % Fallback for very long gaps
    for h = 0:23
        sel = Clean.Hour == h;
        gap = sel & isnan(x);
        x(gap) = median(x(sel),'omitnan');
    end
    Clean.(vars{v}) = x;
end
Clean.GHI_W_m2(isNight) = 0;

%% 7. SYNCHRONIZED PHYSICAL PROFILES
% PV temperature is recalculated so that it matches the cleaned data
P = S.Component_Parameters;
NOCT = P.Value(strcmp(P.Parameter,'PV_NOCT'));
Clean.PV_Temperature_C = Clean.Ambient_Temperature_C + ...
    ((NOCT-20)/800).*Clean.GHI_W_m2;

Clean_Data = Clean(:,{'Timestamp','Day_Of_Year','Hour','Month','GHI_W_m2', ...
    'Ambient_Temperature_C','PV_Temperature_C','Cloud_Factor', ...
    'Agricultural_Load_kW','Hydrogen_Demand_kg_per_hour'});

%% 8. NORMALIZATION FOR OPTIMIZER (MIN-MAX, 0 to 1)
normVars = {'GHI_W_m2','Ambient_Temperature_C','PV_Temperature_C', ...
            'Agricultural_Load_kW','Hydrogen_Demand_kg_per_hour'};
nNorm = numel(normVars);
Min_Value = zeros(nNorm,1);
Max_Value = zeros(nNorm,1);
Norm_Data = Clean_Data(:,{'Timestamp'});

for v = 1:nNorm
    x = Clean_Data.(normVars{v});
    Min_Value(v) = min(x);
    Max_Value(v) = max(x);
    range = Max_Value(v) - Min_Value(v);
    if range == 0
        range = 1;
    end
    Norm_Data.([normVars{v} '_norm']) = (x - Min_Value(v))./range;
end

Variable = normVars';
Scaling = table(Variable,Min_Value,Max_Value);
% Inverse: x = x_norm.*(Max_Value - Min_Value) + Min_Value

%% 9. VALIDATION
assert(height(Clean_Data) == 8760,'Record count is not 8760.');
assert(all(diff(Clean_Data.Timestamp) == hours(1)),'Timeline is not hourly.');
assert(~any(any(ismissing(Clean_Data))),'Missing values still present.');
normValues = Norm_Data{:,2:end};
assert(all(normValues(:) >= 0 & normValues(:) <= 1),'Normalization error.');

Variable = vars';
Quality_Report = table(Variable,missingCount,invalidCount,outlierCount, ...
    'VariableNames',{'Variable','Missing','Invalid','Outliers'});

fprintf('\n========== PREPROCESSING COMPLETED ==========\n');
fprintf('Records                : %d\n',height(Clean_Data));
fprintf('Off-hour timestamps    : %d\n',offGridCount);
fprintf('Duplicate records      : %d\n',duplicateCount);
fprintf('Missing hourly records : %d\n',missingRows);
fprintf('Outside 2025           : %d\n\n',outsideCount);
disp(Quality_Report);
disp(Scaling);

%% 10. SAVE OUTPUTS
save(fullfile(datasetFolder,[outName '.mat']), ...
    'Clean_Data','Norm_Data','Scaling','Quality_Report');

excelFile = fullfile(datasetFolder,[outName '.xlsx']);
if isfile(excelFile)
    delete(excelFile);
end
writetable(Clean_Data,excelFile,'Sheet','Clean_Data');
writetable(Norm_Data,excelFile,'Sheet','Normalized_Data');
writetable(Scaling,excelFile,'Sheet','Scaling_Parameters');
writetable(Quality_Report,excelFile,'Sheet','Quality_Report');

%% LOCAL FUNCTIONS
function ref = sameHourMedian(x,hourOfDay,windowDays)
    % Moving median across days, separately for each hour of the day
    ref = nan(size(x));
    for h = 0:23
        sel = hourOfDay == h;
        ref(sel) = movmedian(x(sel),windowDays,'omitnan');
    end
end

function x = fillShortGaps(x,maxGap)
    % Linear interpolation only for gaps up to maxGap samples
    gap = isnan(x);
    edges = diff([false; gap; false]);
    first = find(edges == 1);
    last = find(edges == -1) - 1;
    for k = 1:numel(first)
        a = first(k);
        b = last(k);
        if b-a+1 <= maxGap && a > 1 && b < numel(x)
            x(a:b) = interp1([a-1 b+1],[x(a-1) x(b+1)],a:b);
        end
    end
end
%% STEP 4: AGRIVOLTAIC PV MODEL
% P_PV(t) = P_rated * G(t)/1000 * f_T(t) * f_derate * f_shade(t)
% Input : Preprocessed_Data.mat (Step 3) - original units only
% Output: hourly, daily, monthly, annual PV energy and shading impact

%% 1. LOAD DATA
scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');
if ~exist(resultFolder,'dir'), mkdir(resultFolder); end

D = load(fullfile(datasetFolder,'Preprocessed_Data.mat'),'Clean_Data');
C = load(fullfile(datasetFolder,'Synthetic_Agrivoltaic_Dataset.mat'), ...
    'Component_Parameters');
data = D.Clean_Data;
P = C.Component_Parameters;
getP = @(name) P.Value(strcmp(P.Parameter,name));

%% 2. PARAMETERS
P_rated  = getP('PV_Rated_Capacity');           % kW
f_derate = getP('PV_Derating_Factor');
gammaT   = getP('PV_Temperature_Coefficient');  % per deg C
f_shadeC = getP('PV_Shading_Factor');
eta      = getP('PV_Module_Efficiency');
T_ref    = 25;                                  % deg C

% Crop-side assumptions (replace with site and crop values)
GCR = 0.35;          % ground coverage ratio = module area / land area
tau = 0.00;          % light transmission of module (0 = opaque)
cropMinLight = 0.60; % minimum light fraction needed by the crop

%% 3. HOURLY PV MODEL
t  = data.Timestamp;
G  = data.GHI_W_m2;            % GHI used as panel irradiance (no tilt model)
Tc = data.PV_Temperature_C;

f_T = 1 + gammaT.*(Tc - T_ref);
f_shade = f_shadeC.*ones(size(G));  % replace with hourly profile if known

P_PV = P_rated.*(G./1000).*f_T.*f_derate.*f_shade;    % kW
P_PV = min(max(P_PV,0),P_rated);
P_noShade = P_rated.*(G./1000).*f_T.*f_derate;
P_noShade = min(max(P_noShade,0),P_rated);

%% 4. DAILY, MONTHLY AND ANNUAL ENERGY (1-hour step: kW = kWh)
[dayID,Date] = findgroups(dateshift(t,'start','day'));
E_daily         = splitapply(@sum,P_PV,dayID);
E_daily_noShade = splitapply(@sum,P_noShade,dayID);
monthID   = month(t);
E_monthly = accumarray(monthID,P_PV);
L_monthly = accumarray(monthID,P_noShade - P_PV);

E_annual         = sum(P_PV);
E_annual_noShade = sum(P_noShade);
E_loss           = E_annual_noShade - E_annual;
specificYield    = E_annual/P_rated;             % kWh/kWp
CF               = E_annual/(P_rated*numel(P_PV))*100;

%% 5. CROP-COMPATIBLE SHADING IMPACT (area-average estimate)
moduleArea = P_rated/eta;                        % m^2 (at 1 kW/m^2)
landArea   = moduleArea/GCR;                     % m^2
cropLight  = 1 - GCR*(1 - tau);                  % fraction of open field
isCompatible = cropLight >= cropMinLight;

GCR_range   = 0.20:0.05:0.60;
light_range = 1 - GCR_range.*(1 - tau);
land_range  = moduleArea./GCR_range;

%% 6. PRINT RESULTS
fprintf('\n========== PV MODEL RESULTS ==========\n');
fprintf('Annual PV energy          : %.0f kWh\n',E_annual);
fprintf('Average daily PV energy   : %.1f kWh\n',mean(E_daily));
fprintf('Min / Max daily energy    : %.1f / %.1f kWh\n',min(E_daily),max(E_daily));
fprintf('Peak hourly PV power      : %.1f kW\n',max(P_PV));
fprintf('Specific yield            : %.0f kWh/kWp\n',specificYield);
fprintf('Capacity factor           : %.1f %%\n',CF);
fprintf('Annual shading loss       : %.0f kWh (%.1f %%)\n', ...
    E_loss,100*E_loss/E_annual_noShade);
fprintf('Module / Land area        : %.0f / %.0f m^2\n',moduleArea,landArea);
fprintf('Light reaching crop       : %.0f %%\n',100*cropLight);
if isCompatible
    fprintf('Crop light requirement    : SATISFIED\n');
else
    fprintf('Crop light requirement    : NOT SATISFIED\n');
end

%% 7. SAVE RESULTS
PV_Hourly = table(t,G,Tc,f_T,f_shade,P_PV, ...
    'VariableNames',{'Timestamp','GHI_W_m2','PV_Temperature_C', ...
    'f_T','f_shade','PV_Power_kW'});
PV_Daily = table(Date,E_daily,E_daily_noShade, ...
    'VariableNames',{'Date','PV_Energy_kWh','No_Shade_Energy_kWh'});

save(fullfile(resultFolder,'PV_Results.mat'), ...
    'PV_Hourly','PV_Daily','E_monthly','E_annual','E_loss','cropLight','landArea');
excelFile = fullfile(resultFolder,'PV_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(PV_Hourly,excelFile,'Sheet','Hourly');
writetable(PV_Daily,excelFile,'Sheet','Daily');

%% STEP 5: BATTERY ENERGY STORAGE SYSTEM (BESS) MODEL
% Theorem 1:
%   E_B(t+1) = E_B(t) + eta_ch*P_ch(t)*dt - P_dis(t)*dt/eta_dis
%   SOC(t)   = E_B(t)/E_max*100,   SOC_min <= SOC(t) <= SOC_max
% Dispatch : PV -> farm load first, surplus charges the battery,
%            deficit is supplied by the battery (PEM is added later)

%% 1. LOAD DATA
scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');

A = load(fullfile(resultFolder,'PV_Results.mat'),'PV_Hourly');
B = load(fullfile(datasetFolder,'Preprocessed_Data.mat'),'Clean_Data');
C = load(fullfile(datasetFolder,'Synthetic_Agrivoltaic_Dataset.mat'), ...
    'Component_Parameters');

t      = B.Clean_Data.Timestamp;
P_load = B.Clean_Data.Agricultural_Load_kW;
P_PV   = A.PV_Hourly.PV_Power_kW;
assert(isequal(t,A.PV_Hourly.Timestamp), ...
    'Timestamps differ. Run pv_model.m again.');

P = C.Component_Parameters;
getP = @(name) P.Value(strcmp(P.Parameter,name));

%% 2. BATTERY PARAMETERS
E_max     = getP('BESS_Capacity');              % kWh
SOC_min   = getP('BESS_SOC_Min');               % fraction
SOC_max   = getP('BESS_SOC_Max');               % fraction
eta_ch    = getP('BESS_Charge_Efficiency');
eta_dis   = getP('BESS_Discharge_Efficiency');
P_ch_max  = getP('BESS_Max_Charge_Power');      % kW
P_dis_max = getP('BESS_Max_Discharge_Power');   % kW
SOC_init  = 0.50;                               % assumed initial SOC
dt        = 1;                                  % hour

E_low  = SOC_min*E_max;
E_high = SOC_max*E_max;

%% 3. HOURLY SIMULATION
N = numel(t);
E_B       = zeros(N+1,1);    % E_B(1) = start of first hour
P_ch      = zeros(N,1);
P_dis     = zeros(N,1);
P_surplus = zeros(N,1);      % available for PEM / curtailment
P_unmet   = zeros(N,1);      % load not supplied
E_B(1) = SOC_init*E_max;

for k = 1:N
    net = P_PV(k) - P_load(k);
    if net >= 0
        % Charge: limited by surplus, power rating and free capacity
        room = (E_high - E_B(k))/(eta_ch*dt);
        P_ch(k) = max(0,min([net, P_ch_max, room]));
        P_surplus(k) = net - P_ch(k);
    else
        % Discharge: limited by deficit, power rating and stored energy
        available = (E_B(k) - E_low)*eta_dis/dt;
        P_dis(k) = max(0,min([-net, P_dis_max, available]));
        P_unmet(k) = -net - P_dis(k);
    end

    % Theorem 1
    E_B(k+1) = E_B(k) + eta_ch*P_ch(k)*dt - P_dis(k)*dt/eta_dis;
end

SOC = E_B(2:end)/E_max*100;  % SOC at the end of each hour

%% 4. CONSTRAINT CHECKS
tol = 1e-6;
Constraint = {'Battery capacity';'Minimum SOC';'Maximum SOC'; ...
    'Charging power limit';'Discharging power limit'; ...
    'No simultaneous charge and discharge';'Theorem 1 energy balance'; ...
    'Power balance'};

theoremError = max(abs(diff(E_B) - ...
    (eta_ch*P_ch*dt - P_dis*dt/eta_dis)));
balanceError = max(abs(P_PV + P_dis + P_unmet - ...
    P_load - P_ch - P_surplus));

Passed = [all(E_B >= -tol & E_B <= E_max + tol);
          all(E_B >= E_low - tol);
          all(E_B <= E_high + tol);
          all(P_ch <= P_ch_max + tol);
          all(P_dis <= P_dis_max + tol);
          ~any(P_ch > tol & P_dis > tol);
          theoremError < tol;
          balanceError < tol];
Constraint_Check = table(Constraint,Passed);

%% 5. PERFORMANCE SUMMARY
E_charge    = sum(P_ch)*dt;
E_discharge = sum(P_dis)*dt;
usable      = E_high - E_low;
cycles      = (E_discharge/eta_dis)/usable;     % equivalent full cycles
lossBESS    = (1-eta_ch)*E_charge + (1/eta_dis - 1)*E_discharge;
LPSP        = 100*sum(P_unmet)/sum(P_load);     % loss of power supply

fprintf('\n========== BESS MODEL RESULTS ==========\n');
fprintf('Annual charging energy    : %.0f kWh\n',E_charge);
fprintf('Annual discharging energy : %.0f kWh\n',E_discharge);
fprintf('Battery losses            : %.0f kWh\n',lossBESS);
fprintf('Equivalent full cycles    : %.1f\n',cycles);
fprintf('SOC min / max             : %.1f / %.1f %%\n',min(SOC),max(SOC));
fprintf('Peak charge / discharge   : %.1f / %.1f kW\n',max(P_ch),max(P_dis));
fprintf('Surplus PV for PEM        : %.0f kWh\n',sum(P_surplus)*dt);
fprintf('Unmet farm load           : %.1f kWh (LPSP %.2f %%)\n', ...
    sum(P_unmet)*dt,LPSP);
disp(Constraint_Check);

%% 6. SAVE RESULTS
BESS_Hourly = table(t,P_PV,P_load,P_ch,P_dis,E_B(2:end),SOC, ...
    P_surplus,P_unmet,'VariableNames',{'Timestamp','PV_Power_kW', ...
    'Load_kW','Charge_Power_kW','Discharge_Power_kW', ...
    'Battery_Energy_kWh','SOC_percent','Surplus_Power_kW', ...
    'Unmet_Load_kW'});

save(fullfile(resultFolder,'BESS_Results.mat'), ...
    'BESS_Hourly','Constraint_Check','cycles','LPSP');
excelFile = fullfile(resultFolder,'BESS_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(BESS_Hourly,excelFile,'Sheet','Hourly');
writetable(Constraint_Check,excelFile,'Sheet','Constraints');

%% STEP 6: PEM ELECTROLYZER MODEL
% H2_prod(t) = P_el(t)*dt/SEC        (kg), SEC in kWh/kg
% Rule: surplus < minimum load -> OFF
%       surplus > rated power  -> limited to rated power
% Input: surplus PV power from BESS_Results.mat (Step 5)

%% 1. LOAD DATA
scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');

A = load(fullfile(resultFolder,'BESS_Results.mat'),'BESS_Hourly');
B = load(fullfile(datasetFolder,'Preprocessed_Data.mat'),'Clean_Data');
C = load(fullfile(datasetFolder,'Synthetic_Agrivoltaic_Dataset.mat'), ...
    'Component_Parameters');

t         = A.BESS_Hourly.Timestamp;
P_surplus = A.BESS_Hourly.Surplus_Power_kW;
H2_demand = B.Clean_Data.Hydrogen_Demand_kg_per_hour;
assert(isequal(t,B.Clean_Data.Timestamp), ...
    'Timestamps differ. Run bess_model.m again.');

P = C.Component_Parameters;
getP = @(name) P.Value(strcmp(P.Parameter,name));

%% 2. PEM PARAMETERS
P_rated  = getP('PEM_Rated_Power');              % kW
minFrac  = getP('PEM_Minimum_Load_Fraction');
SEC      = getP('PEM_SEC');                      % kWh/kg
P_min    = minFrac*P_rated;                      % minimum operating power
P_max    = P_rated;                              % maximum operating power
dt       = 1;                                    % hour
LHV      = 33.33;                                % kWh/kg
HHV      = 39.41;                                % kWh/kg

%% 3. HOURLY OPERATION
isON = P_surplus >= P_min;
P_el = zeros(size(P_surplus));
P_el(isON) = min(P_surplus(isON),P_max);

H2_prod   = P_el.*dt./SEC;                       % kg in each hour
P_unused  = P_surplus - P_el;                    % curtailed power
loadRatio = 100*P_el./P_rated;                   % percent

%% 4. EFFICIENCY
eff_LHV = 100*LHV/SEC;
eff_HHV = 100*HHV/SEC;

%% 5. CONSTRAINT CHECKS
tol = 1e-6;
Constraint = {'Rated capacity not exceeded';'Minimum load when ON'; ...
    'OFF below minimum load';'Uses only surplus power'; ...
    'SEC energy balance'};
Passed = [all(P_el <= P_rated + tol);
          all(P_el(isON) >= P_min - tol);
          all(P_el(P_surplus < P_min) == 0);
          all(P_el <= P_surplus + tol);
          abs(sum(H2_prod)*SEC - sum(P_el)*dt) < tol];
Constraint_Check = table(Constraint,Passed);

%% 6. DAILY AND ANNUAL SUMMARY
[dayID,Date] = findgroups(dateshift(t,'start','day'));
H2_daily     = splitapply(@sum,H2_prod,dayID);
Demand_daily = splitapply(@sum,H2_demand,dayID);
H2_monthly   = accumarray(month(t),H2_prod);

H2_annual     = sum(H2_prod);
Demand_annual = sum(H2_demand);
E_PEM         = sum(P_el)*dt;
onHours       = sum(isON);
startups      = sum(diff([false; isON]) == 1);
CF_PEM        = 100*E_PEM/(P_rated*numel(t)*dt);

fprintf('\n========== PEM MODEL RESULTS ==========\n');
fprintf('Rated / Minimum power     : %.1f / %.1f kW\n',P_rated,P_min);
fprintf('SEC                       : %.1f kWh/kg\n',SEC);
fprintf('Efficiency (LHV / HHV)    : %.1f / %.1f %%\n',eff_LHV,eff_HHV);
fprintf('Annual PEM energy         : %.0f kWh\n',E_PEM);
fprintf('Annual H2 production      : %.1f kg\n',H2_annual);
fprintf('Average daily production  : %.2f kg\n',mean(H2_daily));
fprintf('Annual H2 demand          : %.1f kg\n',Demand_annual);
fprintf('Operating hours / startups: %d / %d\n',onHours,startups);
fprintf('Capacity factor           : %.1f %%\n',CF_PEM);
fprintf('Unused surplus energy     : %.0f kWh\n',sum(P_unused)*dt);
disp(Constraint_Check);

%% 7. SAVE RESULTS
PEM_Hourly = table(t,P_surplus,P_el,double(isON),loadRatio,H2_prod, ...
    H2_demand,P_unused,'VariableNames',{'Timestamp','Surplus_Power_kW', ...
    'PEM_Power_kW','PEM_ON','Load_Percent','H2_Production_kg', ...
    'H2_Demand_kg','Unused_Power_kW'});

save(fullfile(resultFolder,'PEM_Results.mat'), ...
    'PEM_Hourly','Constraint_Check','H2_annual','eff_LHV','eff_HHV');
excelFile = fullfile(resultFolder,'PEM_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(PEM_Hourly,excelFile,'Sheet','Hourly');
writetable(Constraint_Check,excelFile,'Sheet','Constraints');

%% STEP 7: HYDROGEN STORAGE MODEL
% Theorem 3:
%   M_H(t+1) = M_H(t) + H_prod(t) - H_dem(t) - H_loss(t)
%   0 <= M_H(t) <= M_H,max
% H_dem in the balance is the demand actually SUPPLIED.
% Shortage = requested demand - supplied demand.
% The PEM is reduced or switched OFF here when the tank is full.

%% 1. LOAD DATA
scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');

A = load(fullfile(resultFolder,'PEM_Results.mat'),'PEM_Hourly');
C = load(fullfile(datasetFolder,'Synthetic_Agrivoltaic_Dataset.mat'), ...
    'Component_Parameters');

t         = A.PEM_Hourly.Timestamp;
P_request = A.PEM_Hourly.PEM_Power_kW;       % PEM power without tank limit
P_surplus = A.PEM_Hourly.Surplus_Power_kW;
H_request = A.PEM_Hourly.H2_Demand_kg;

P = C.Component_Parameters;
getP = @(name) P.Value(strcmp(P.Parameter,name));

%% 2. PARAMETERS
M_max    = getP('H2_Tank_Max_Capacity');           % kg
M_init   = getP('H2_Tank_Initial_Inventory');      % kg
lossFrac = getP('H2_Tank_Initial_Loss_Fraction');  % fraction per hour
SEC      = getP('PEM_SEC');                        % kWh/kg
P_min    = getP('PEM_Minimum_Load_Fraction')*getP('PEM_Rated_Power');
dt       = 1;                                      % hour

% Assumed control setting: after the tank fills, PEM restarts only when
% inventory falls to this fraction (avoids frequent ON/OFF switching)
restartLevel = 0.90;

%% 3. HOURLY SIMULATION
N = numel(t);
M_H    = zeros(N+1,1);   % M_H(1) = start of first hour
H_prod = zeros(N,1);
H_sup  = zeros(N,1);
H_loss = zeros(N,1);
P_PEM  = zeros(N,1);
M_H(1) = M_init;
tankLocked = false;

for k = 1:N
    H_loss(k) = lossFrac*M_H(k)*dt;
    stored = M_H(k) - H_loss(k);

    if tankLocked && M_H(k) <= restartLevel*M_max
        tankLocked = false;
    end

    power = P_request(k);
    if tankLocked
        power = 0;
    end
    prod = power*dt/SEC;

    % Largest production that fits after supplying this hour's demand
    maxProd = M_max - stored + min(H_request(k),stored + prod);
    if prod > maxProd
        tankLocked = true;
        power = maxProd*SEC/dt;
        if power < P_min          % cannot run below minimum load
            power = 0;
        end
        prod = power*dt/SEC;
    end

    P_PEM(k)  = power;
    H_prod(k) = prod;
    H_sup(k)  = min(H_request(k),stored + prod);

    % Theorem 3
    M_H(k+1) = M_H(k) + H_prod(k) - H_sup(k) - H_loss(k);
end

Inventory  = M_H(2:end);                 % at the end of each hour
H_shortage = H_request - H_sup;
H_shortage(abs(H_shortage) < 1e-9) = 0;
P_curtail  = P_surplus - P_PEM;

satisfaction = 100*ones(N,1);            % 100 % when there is no demand
hasDemand = H_request > 0;
satisfaction(hasDemand) = 100*H_sup(hasDemand)./H_request(hasDemand);

%% 4. CONSTRAINT CHECKS
tol = 1e-6;
Constraint = {'Inventory not negative';'Tank capacity not exceeded'; ...
    'Supply not more than demand';'PEM OFF or above minimum load'; ...
    'PEM within surplus power';'Theorem 3 mass balance'};
massError = abs(M_H(end) - M_init - ...
    (sum(H_prod) - sum(H_sup) - sum(H_loss)));
Passed = [all(M_H >= -tol);
          all(M_H <= M_max + tol);
          all(H_sup <= H_request + tol);
          all(P_PEM == 0 | P_PEM >= P_min - tol);
          all(P_PEM <= P_surplus + tol);
          massError < tol];
Constraint_Check = table(Constraint,Passed);

%% 5. SUMMARY
demandMet = 100*sum(H_sup)/sum(H_request);
startups  = sum(diff([false; P_PEM > 0]) == 1);

fprintf('\n========== HYDROGEN STORAGE RESULTS ==========\n');
fprintf('Annual H2 production      : %.1f kg\n',sum(H_prod));
fprintf('Annual H2 demand          : %.1f kg\n',sum(H_request));
fprintf('Annual H2 supplied        : %.1f kg\n',sum(H_sup));
fprintf('Annual H2 shortage        : %.2f kg\n',sum(H_shortage));
fprintf('Demand satisfaction       : %.2f %%\n',demandMet);
fprintf('Shortage hours            : %d\n',sum(H_shortage > 0));
fprintf('Inventory min / max       : %.1f / %.1f kg\n', ...
    min(Inventory),max(Inventory));
fprintf('Final inventory           : %.1f kg\n',Inventory(end));
fprintf('Actual PEM energy         : %.0f kWh\n',sum(P_PEM)*dt);
fprintf('PEM startups              : %d\n',startups);
fprintf('Curtailed PV energy       : %.0f kWh\n',sum(P_curtail)*dt);
disp(Constraint_Check);

%% 6. SAVE RESULTS
H2_Hourly = table(t,P_PEM,H_prod,H_request,H_sup,H_shortage, ...
    satisfaction,H_loss,Inventory,P_curtail, ...
    'VariableNames',{'Timestamp','PEM_Power_kW','H2_Production_kg', ...
    'H2_Demand_kg','H2_Supplied_kg','H2_Shortage_kg', ...
    'Satisfaction_percent','H2_Loss_kg','Tank_Inventory_kg', ...
    'Curtailed_Power_kW'});

save(fullfile(resultFolder,'H2_Storage_Results.mat'), ...
    'H2_Hourly','Constraint_Check','demandMet');
excelFile = fullfile(resultFolder,'H2_Storage_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(H2_Hourly,excelFile,'Sheet','Hourly');
writetable(Constraint_Check,excelFile,'Sheet','Constraints');

%% STEP 8: INTEGRATED ENERGY MANAGEMENT SYSTEM
% Priority: PV -> 1) farm load -> 2) BESS charge -> 3) PEM -> 4) H2 tank
% Deficit : BESS discharge -> unmet load
% Balance : P_PV + P_dis + P_unmet = P_ag + P_ch + P_el + P_curt

%% 1. LOAD DATA
scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');

A = load(fullfile(resultFolder,'PV_Results.mat'),'PV_Hourly');
B = load(fullfile(datasetFolder,'Preprocessed_Data.mat'),'Clean_Data');
C = load(fullfile(datasetFolder,'Synthetic_Agrivoltaic_Dataset.mat'), ...
    'Component_Parameters');

t      = B.Clean_Data.Timestamp;
P_PV   = A.PV_Hourly.PV_Power_kW;
P_load = B.Clean_Data.Agricultural_Load_kW;
H_dem  = B.Clean_Data.Hydrogen_Demand_kg_per_hour;
assert(isequal(t,A.PV_Hourly.Timestamp),'Timestamps differ.');

%% 2. SYSTEM PARAMETERS
P = C.Component_Parameters;
getP = @(name) P.Value(strcmp(P.Parameter,name));

par.E_max     = getP('BESS_Capacity');
par.E_low     = getP('BESS_SOC_Min')*par.E_max;
par.E_high    = getP('BESS_SOC_Max')*par.E_max;
par.eta_ch    = getP('BESS_Charge_Efficiency');
par.eta_dis   = getP('BESS_Discharge_Efficiency');
par.P_ch_max  = getP('BESS_Max_Charge_Power');
par.P_dis_max = getP('BESS_Max_Discharge_Power');
par.E_init    = 0.50*par.E_max;                  % assumed initial SOC
par.P_el_max  = getP('PEM_Rated_Power');
par.P_el_min  = getP('PEM_Minimum_Load_Fraction')*par.P_el_max;
par.SEC       = getP('PEM_SEC');
par.M_max     = getP('H2_Tank_Max_Capacity');
par.M_init    = getP('H2_Tank_Initial_Inventory');
par.lossFrac  = getP('H2_Tank_Initial_Loss_Fraction');
par.restart   = 0.90;                            % PEM restart level
par.dt        = 1;                               % hour

%% 3. RUN THE EMS
% Baseline = research case. Stress = low PV and high load, used only to
% test the deficit, unmet-load and H2-shortage branches.
Baseline = simulate_ems(t,P_PV,P_load,H_dem,par);
Stress   = simulate_ems(t,0.20*P_PV,1.50*P_load,H_dem,par);

%% 4. PERFORMANCE SUMMARY
printSummary('BASELINE',Baseline);
printSummary('STRESS TEST (not a research result)',Stress);

%% 5. SAVE RESULTS
save(fullfile(resultFolder,'EMS_Results.mat'),'Baseline','Stress','par');
excelFile = fullfile(resultFolder,'EMS_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(Baseline.Hourly,excelFile,'Sheet','Hourly');

%% LOCAL FUNCTIONS
function R = simulate_ems(t,P_PV,P_load,H_dem,par)
    N  = numel(t);
    dt = par.dt;
    E = zeros(N+1,1);  E(1) = par.E_init;    % battery energy, kWh
    M = zeros(N+1,1);  M(1) = par.M_init;    % tank inventory, kg
    [P_ch,P_dis,P_el,P_curt,P_unmet] = deal(zeros(N,1));
    [H_prod,H_sup,H_loss] = deal(zeros(N,1));
    locked = false;

    for k = 1:N
        % Priority 1: farm load
        net = P_PV(k) - P_load(k);
        surplus = max(net,0);
        deficit = max(-net,0);

        % Priority 2: charge BESS, or discharge it in a deficit
        room  = max(0,(par.E_high - E(k))/(par.eta_ch*dt));
        avail = max(0,(E(k) - par.E_low)*par.eta_dis/dt);
        P_ch(k)    = min([surplus, par.P_ch_max, room]);
        P_dis(k)   = min([deficit, par.P_dis_max, avail]);
        P_unmet(k) = deficit - P_dis(k);
        remaining  = surplus - P_ch(k);

        % Priority 3: PEM, limited by rating, minimum load and tank space
        H_loss(k) = par.lossFrac*M(k)*dt;
        stored = M(k) - H_loss(k);
        if locked && M(k) <= par.restart*par.M_max
            locked = false;
        end
        power = 0;
        if ~locked && remaining >= par.P_el_min
            power = min(remaining,par.P_el_max);
        end
        prod = power*dt/par.SEC;
        maxProd = par.M_max - stored + min(H_dem(k),stored + prod);
        if prod > maxProd
            locked = true;
            power = maxProd*par.SEC/dt;
            if power < par.P_el_min
                power = 0;
            end
            prod = power*dt/par.SEC;
        end
        P_el(k)   = power;
        H_prod(k) = prod;
        P_curt(k) = remaining - power;

        % Priority 4: hydrogen storage and supply
        H_sup(k) = min(H_dem(k),stored + prod);
        E(k+1) = E(k) + par.eta_ch*P_ch(k)*dt - P_dis(k)*dt/par.eta_dis;
        M(k+1) = M(k) + H_prod(k) - H_sup(k) - H_loss(k);
    end

    Residual = (P_PV + P_dis + P_unmet) - (P_load + P_ch + P_el + P_curt);
    H_short  = H_dem - H_sup;
    H_short(abs(H_short) < 1e-9) = 0;
    SOC = 100*E(2:end)/par.E_max;
    Inventory = M(2:end);

    R.Hourly = table(t,P_PV,P_load,P_ch,P_dis,P_el,P_curt,P_unmet, ...
        SOC,H_prod,H_dem,H_sup,H_short,H_loss,Inventory,Residual);
    R.E = E;
    R.M = M;
    R.LPSP = 100*sum(P_unmet)/sum(P_load);
    R.H2_satisfaction = 100*sum(H_sup)/sum(H_dem);
end

function printSummary(name,R)
    H = R.Hourly;
    fprintf('\n========== EMS RESULTS: %s ==========\n',name);
    fprintf('PV energy            : %.0f kWh\n',sum(H.P_PV));
    fprintf('Farm load demand     : %.0f kWh\n',sum(H.P_load));
    fprintf('BESS charge / disch. : %.0f / %.0f kWh\n', ...
        sum(H.P_ch),sum(H.P_dis));
    fprintf('PEM energy           : %.0f kWh\n',sum(H.P_el));
    fprintf('Curtailed energy     : %.0f kWh\n',sum(H.P_curt));
    fprintf('Unmet farm load      : %.0f kWh (LPSP %.2f %%)\n', ...
        sum(H.P_unmet),R.LPSP);
    fprintf('H2 produced / supplied: %.1f / %.1f kg\n', ...
        sum(H.H_prod),sum(H.H_sup));
    fprintf('H2 shortage          : %.1f kg (satisfaction %.2f %%)\n', ...
        sum(H.H_short),R.H2_satisfaction);
end

%% STEP 9: VALIDATE THE INTEGRATED MODEL (before AW-MO-SFOA)
scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');
S = load(fullfile(resultFolder,'EMS_Results.mat'),'Baseline','Stress','par');

Report_Baseline = checkCase(S.Baseline,S.par);
Report_Stress   = checkCase(S.Stress,S.par);

fprintf('\n===== VALIDATION: BASELINE =====\n');   disp(Report_Baseline);
fprintf('\n===== VALIDATION: STRESS TEST =====\n'); disp(Report_Stress);

%% CONSISTENCY WITH THE SEPARATE MODELS (Steps 5 and 7)
V5 = load(fullfile(resultFolder,'BESS_Results.mat'),'BESS_Hourly');
V7 = load(fullfile(resultFolder,'H2_Storage_Results.mat'),'H2_Hourly');
H = S.Baseline.Hourly;

Comparison = {'BESS charge';'BESS discharge';'PEM power'; ...
    'Tank inventory';'H2 supplied'};
Max_Difference = [
    max(abs(H.P_ch      - V5.BESS_Hourly.Charge_Power_kW));
    max(abs(H.P_dis     - V5.BESS_Hourly.Discharge_Power_kW));
    max(abs(H.P_el      - V7.H2_Hourly.PEM_Power_kW));
    max(abs(H.Inventory - V7.H2_Hourly.Tank_Inventory_kg));
    max(abs(H.H_sup     - V7.H2_Hourly.H2_Supplied_kg))];
Match = Max_Difference < 1e-6;
Consistency = table(Comparison,Max_Difference,Match);
fprintf('\n===== EMS vs STEPS 5-7 =====\n'); disp(Consistency);

writeFile = fullfile(resultFolder,'Validation_Report.xlsx');
if isfile(writeFile), delete(writeFile); end
writetable(Report_Baseline,writeFile,'Sheet','Baseline');
writetable(Report_Stress,writeFile,'Sheet','Stress');
writetable(Consistency,writeFile,'Sheet','Consistency');

assert(all(Report_Baseline.Passed) && all(Report_Stress.Passed) ...
    && all(Match),'VALIDATION FAILED. Do not start optimization.');
fprintf('ALL VALIDATIONS PASSED. Model is ready for optimization.\n');

%% LOCAL FUNCTION
function Report = checkCase(R,par)
    H = R.Hourly;
    tol = 1e-6;
    residual = (H.P_PV + H.P_dis + H.P_unmet) - ...
               (H.P_load + H.P_ch + H.P_el + H.P_curt);
    served = H.P_PV + H.P_dis - H.P_ch - H.P_el - H.P_curt;
    on = H.P_el > tol;
    flows = [H.P_ch H.P_dis H.P_el H.P_curt H.P_unmet];
    eError = diff(R.E) - (par.eta_ch*H.P_ch - H.P_dis/par.eta_dis)*par.dt;
    mError = diff(R.M) - (H.H_prod - H.H_sup - H.H_loss);

    Check = {'Power balance residual';'Battery SOC within limits'; ...
        'No simultaneous charge/discharge';'BESS power limits'; ...
        'PEM within min and rated limits';'H2 inventory within capacity'; ...
        'Served load not above demand';'H2 production non-negative'; ...
        'All power flows non-negative';'Battery energy balance'; ...
        'Hydrogen mass balance'};
    Passed = [
        max(abs(residual)) < tol;
        all(R.E >= par.E_low - tol & R.E <= par.E_high + tol);
        ~any(H.P_ch > tol & H.P_dis > tol);
        all(H.P_ch <= par.P_ch_max + tol & H.P_dis <= par.P_dis_max + tol);
        all(H.P_el(on) >= par.P_el_min - tol & ...
            H.P_el(on) <= par.P_el_max + tol);
        all(R.M >= -tol & R.M <= par.M_max + tol);
        all(served <= H.P_load + tol & served >= -tol);
        all(H.H_prod >= -tol);
        all(flows(:) >= -tol);
        max(abs(eError)) < tol;
        max(abs(mError)) < tol];
    Report = table(Check,Passed);
end
%% AW-MO-SFOA: Adaptive-Weight Multi-Objective Starfish Optimization
% X = [P_PV (kW), E_B (kWh), P_PEM (kW), M_H,max (kg)]
% Objectives: min LCOH, max annual H2, min LPSP, min curtailment
% SFOA updates: Zhong et al., Neural Computing and Applications, 2025.
% The adaptive weights, Pareto archive and acceptance rule are the
% multi-objective extension used in this work.

%% 1. SETTINGS
nPop = 30;  maxIter = 100;  GP = 0.5;  archiveMax = 100;
rng(42);
lb = [ 20   20   5    5];
ub = [150  400  80  100];
D  = numel(lb);

% IMPORTANT MODEL CHOICE
% true  : H2 above farm demand is sold / taken away (export), with tank sized
%         to buffer at least `tankBufferHours` of rated PEM production
% false : Step 7/8 off-grid model (only farm demand; PEM stops when tank is full)
par.exportH2        = true;
par.tankBufferHours = 8;      % minimum tank buffer (hours of rated PEM output)
par.LPSP_max        = 5;      % %, feasibility limit (assumed)
par.H2sat_min       = 95;     % %, feasibility limit (assumed)

% ECONOMIC ASSUMPTIONS (USD): replace with quotes / literature values
%            PV     BESS   PEM    Tank
par.capex = [700    300    1500   600];   % per kW, kWh, kW, kg
par.omFr  = [0.015  0.02   0.03   0.01];  % yearly O&M / capex
par.life  = [25     10     10     20];    % years
par.rate  = 0.08;                         % discount rate

%% 2. LOAD DATA
scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');
A = load(fullfile(resultFolder,'PV_Results.mat'),'PV_Hourly');
B = load(fullfile(datasetFolder,'Preprocessed_Data.mat'),'Clean_Data');
C = load(fullfile(datasetFolder,'Synthetic_Agrivoltaic_Dataset.mat'), ...
    'Component_Parameters');
P = C.Component_Parameters;
getP = @(n) P.Value(strcmp(P.Parameter,n));

par.pvUnit   = A.PV_Hourly.PV_Power_kW/getP('PV_Rated_Capacity'); % per kW
par.load     = B.Clean_Data.Agricultural_Load_kW;
par.h2dem    = B.Clean_Data.Hydrogen_Demand_kg_per_hour;
par.socMin   = getP('BESS_SOC_Min');   par.socMax = getP('BESS_SOC_Max');
par.etaC     = getP('BESS_Charge_Efficiency');
par.etaD     = getP('BESS_Discharge_Efficiency');
par.cRate    = getP('BESS_Max_Charge_Power')/getP('BESS_Capacity');
par.dRate    = getP('BESS_Max_Discharge_Power')/getP('BESS_Capacity');
par.minLoad  = getP('PEM_Minimum_Load_Fraction');
par.SEC      = getP('PEM_SEC');
par.lossFrac = getP('H2_Tank_Initial_Loss_Fraction');

%% 3. INITIAL POPULATION AND ARCHIVE
tic;
X = lb + rand(nPop,D).*(ub - lb);
F = zeros(nPop,4);  V = zeros(nPop,1);
for i = 1:nPop
    [F(i,:),V(i)] = evaluate(X(i,:),par);
end
[AX,AF,AV] = updateArchive(X,F,V,archiveMax);

histW = zeros(maxIter,4);
histBest = zeros(maxIter,4);
histSize = zeros(maxIter,1);
w = 0.25*ones(1,4);

%% 4. MAIN LOOP
for T = 1:maxIter
    % Adaptive weights: random early (explore), spread-based later
    fmin = min(AF,[],1);
    frange = max(AF,[],1) - fmin;  frange(frange == 0) = 1;
    AN = (AF - fmin)./frange;
    tau = T/maxIter;
    wRand = rand(1,4);        wRand = wRand/sum(wRand);
    wData = std(AN,0,1) + eps; wData = wData/sum(wData);
    w = (1-tau)*wRand + tau*wData;

    % Leader: best weighted member, or a least-crowded member
    if rand < 0.7
        [~,b] = min(AN*w');
    else
        [~,order] = sort(crowding(AF),'descend');
        b = order(randi(min(5,numel(order))));
    end
    Xbest = AX(b,:);

    theta = (pi/2)*(T/maxIter);
    Et = ((maxIter - T)/maxIter)*cos(theta);
    explore = rand > GP;
    Xnew = X;

    if explore                          % D <= 5: one-dimensional search
        for i = 1:nPop
            k = randperm(nPop,2);
            p = randi(D);
            A1 = 2*rand - 1;  A2 = 2*rand - 1;
            y = X(i,p) + Et*(A1*(X(k(1),p) - X(i,p)) ...
                           + A2*(Xbest(p) - X(i,p)));
            Xnew(i,p) = min(max(y,lb(p)),ub(p));
        end
    else                                % preying and regeneration
        dm = Xbest - X(randperm(nPop,5),:);
        for i = 1:nPop
            j = randperm(5,2);
            y = X(i,:) + rand*dm(j(1),:) + rand*dm(j(2),:);
            if i == nPop
                y = exp(-T*nPop/maxIter)*X(i,:);
            end
            Xnew(i,:) = min(max(y,lb),ub);
        end
    end

    Fn = zeros(nPop,4);  Vn = zeros(nPop,1);
    for i = 1:nPop
        [Fn(i,:),Vn(i)] = evaluate(Xnew(i,:),par);
    end

    % Acceptance: feasibility, then dominance, then weighted score
    for i = 1:nPop
        sNew = ((Fn(i,:) - fmin)./frange)*w';
        sOld = ((F(i,:)  - fmin)./frange)*w';
        if Vn(i) < V(i)
            accept = true;
        elseif Vn(i) > V(i)
            accept = false;
        elseif dominates(Fn(i,:),F(i,:))
            accept = true;
        elseif dominates(F(i,:),Fn(i,:))
            accept = false;
        else
            accept = sNew <= sOld;
        end
        if accept || (~explore && i == nPop)
            X(i,:) = Xnew(i,:);  F(i,:) = Fn(i,:);  V(i) = Vn(i);
        end
    end

    [AX,AF,AV] = updateArchive([AX;Xnew],[AF;Fn],[AV;Vn],archiveMax);

    histW(T,:) = w;
    histBest(T,:) = min(AF,[],1);
    histSize(T) = size(AF,1);
    if mod(T,10) == 0
        fprintf('Iteration %3d | archive %3d | feasible %d\n', ...
            T,size(AF,1),all(AV == 0));
    end
end
t_awmosfoa = toc;
assert(all(AV == 0),'No feasible design found. Check bounds and limits.');

%% 5. SELECT COMPROMISE SOLUTION (weighted distance to ideal: LCOH & H2 prioritized)
fmin = min(AF,[],1);
frange = max(AF,[],1) - fmin;  frange(frange == 0) = 1;
AN = (AF - fmin)./frange;
compW = [0.40, 0.35, 0.15, 0.10];
[~,iBest] = min(sqrt((AN.^2) * compW'));
Xopt = AX(iBest,:);
baseX = [100 200 30 50];

names = {'Compromise';'Min LCOH';'Max H2';'Min LPSP';'Min curtailment'; ...
    'Baseline'};
idx = zeros(5,1);  idx(1) = iBest;
for j = 1:4
    [~,idx(j+1)] = min(AF(:,j));
end
S  = [AX(idx,:); baseX];
SF = [AF(idx,:); evaluate(baseX,par)];
Summary = table(names,S(:,1),S(:,2),S(:,3),S(:,4),SF(:,1),-SF(:,2), ...
    SF(:,3),SF(:,4),'VariableNames',{'Design','PV_kW','BESS_kWh', ...
    'PEM_kW','Tank_kg','LCOH_USD_kg','H2_kg_year','LPSP_percent', ...
    'Curtail_percent'});
fprintf('\n========== AW-MO-SFOA RESULTS (exportH2 = %d) ==========\n',par.exportH2);
fprintf('Pareto solutions: %d\n',size(AF,1));
disp(Summary);

%% 6. SAVE RESULTS
H2 = -AF(:,2);
Pareto = table(AX(:,1),AX(:,2),AX(:,3),AX(:,4),AF(:,1),H2,AF(:,3), ...
    AF(:,4),'VariableNames',{'PV_kW','BESS_kWh','PEM_kW','Tank_kg', ...
    'LCOH_USD_kg','H2_kg_year','LPSP_percent','Curtail_percent'});
save(fullfile(resultFolder,'AW_MO_SFOA_Results.mat'), ...
    'Pareto','Summary','Xopt','histW','histBest','histSize','par');
excelFile = fullfile(resultFolder,'AW_MO_SFOA_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(Summary,excelFile,'Sheet','Summary');
writetable(Pareto,excelFile,'Sheet','Pareto_Archive');

%% STEP 12: INTEGRATE MATLAB OPTIMIZATION WITH SIMULINK
% Fast optimization is completed above in MATLAB; selected Pareto candidates
% are validated in the detailed Simulink model.
scriptPath = mfilename('fullpath');
if isempty(scriptPath), matlabFolder = pwd; else, matlabFolder = fileparts(scriptPath); end
projectFolder  = fileparts(matlabFolder);
if ~isfolder(fullfile(projectFolder,'Dataset')) && isfolder(fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen','Dataset'))
    projectFolder = fullfile(matlabFolder,'Agrivoltaic_Green_Hydrogen');
end
datasetFolder  = fullfile(projectFolder,'Dataset');
resultFolder   = fullfile(projectFolder,'Results');
simulinkFolder = fullfile(projectFolder,'Simulink');
if ~isfolder(simulinkFolder), mkdir(simulinkFolder); end

% Prepare Simulink input timeseries if not already saved
simInputFile = fullfile(simulinkFolder,'Simulink_Input_Data.mat');
if ~isfile(simInputFile)
    D_sim = load(fullfile(datasetFolder,'Preprocessed_Data.mat'),'Clean_Data');
    P_sim = load(fullfile(resultFolder,'PV_Results.mat'),'PV_Hourly');
    PV_power          = double(P_sim.PV_Hourly.PV_Power_kW(:));
    Agricultural_Load = double(D_sim.Clean_Data.Agricultural_Load_kW(:));
    Hydrogen_Demand   = double(D_sim.Clean_Data.Hydrogen_Demand_kg_per_hour(:));
    N_sim = length(PV_power);
    dt_hours = 1;
    t_sim = (0:N_sim-1)' * dt_hours;
    PV_input        = timeseries(PV_power, t_sim);
    Load_input      = timeseries(Agricultural_Load, t_sim);
    H2_demand_input = timeseries(Hydrogen_Demand, t_sim);
    t = t_sim; N = N_sim;
    save(simInputFile,'PV_input','Load_input','H2_demand_input', ...
        'PV_power','Agricultural_Load','Hydrogen_Demand','t','N','dt_hours');
end

S_sim = load(simInputFile);
C_sim = load(fullfile(datasetFolder,'Synthetic_Agrivoltaic_Dataset.mat'),'Component_Parameters');
P_sim_tbl = C_sim.Component_Parameters;
PV_rated_base = P_sim_tbl.Value(strcmp(P_sim_tbl.Parameter,'PV_Rated_Capacity'));

mdl = "Agrivoltaic_Green_Hydrogen";
mdlPath = fullfile(simulinkFolder, mdl + ".slx");
nCand = height(Summary);
Sim_Status   = strings(nCand,1);
Sim_StopTime = nan(nCand,1);
Sim_Message  = strings(nCand,1);

if isfile(mdlPath)
    load_system(mdlPath);
    for i = 1:nCand
        pvCap   = Summary.PV_kW(i);
        bessCap = Summary.BESS_kWh(i);
        pemCap  = Summary.PEM_kW(i);
        tankCap = Summary.Tank_kg(i);

        pvScaled = S_sim.PV_power * (pvCap / PV_rated_base);
        PV_input_cand = timeseries(pvScaled, S_sim.t);

        in = Simulink.SimulationInput(mdl);
        in = in.setVariable("PV_capacity", pvCap);
        in = in.setVariable("Battery_capacity", bessCap);
        in = in.setVariable("Electrolyzer_capacity", pemCap);
        in = in.setVariable("H2_storage_capacity", tankCap);
        in = in.setVariable("PV_input", PV_input_cand);
        in = in.setVariable("Load_input", S_sim.Load_input);
        in = in.setVariable("H2_demand_input", S_sim.H2_demand_input);
        in = in.setModelParameter("StopTime", num2str(S_sim.t(end)));

        try
            out = sim(in);
            Sim_Status(i) = "Passed";
            Sim_StopTime(i) = out.tout(end);
            Sim_Message(i) = "Completed";
        catch ME
            Sim_Status(i) = "Check Model Vars";
            Sim_Message(i) = string(ME.message);
        end
    end
else
    Sim_Status(:)  = "Model Missing";
    Sim_Message(:) = "Agrivoltaic_Green_Hydrogen.slx not found";
end

Simulink_Validation = table(Summary.Design, Summary.PV_kW, Summary.BESS_kWh, ...
    Summary.PEM_kW, Summary.Tank_kg, Sim_Status, Sim_StopTime, Sim_Message, ...
    'VariableNames',{'Design','PV_kW','BESS_kWh','PEM_kW','Tank_kg', ...
    'Status','StopTime_hr','Message'});
fprintf('\n========== STEP 12: SIMULINK VALIDATION RESULTS ==========\n');
disp(Simulink_Validation(:,1:7));
save(fullfile(resultFolder,'Simulink_Validation_Results.mat'),'Simulink_Validation');
excelFile = fullfile(resultFolder,'Simulink_Validation_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(Simulink_Validation,excelFile,'Sheet','Validation');

%% STEP 13: ECONOMIC ANALYSIS
projectLife = 25;       % years
r_econ      = par.rate; % discount rate
H2_price    = 15.0;     % USD/kg (green H2 selling price / avoided fuel cost)

CRF_proj = r_econ / (1 - (1 + r_econ)^(-projectLife));
PVF_proj = (1 - (1 + r_econ)^(-projectLife)) / r_econ;

nDesigns = height(Summary);
Initial_CAPEX_USD   = zeros(nDesigns,1);
Annual_OPEX_USD     = zeros(nDesigns,1);
Replacement_PV_USD  = zeros(nDesigns,1);
Salvage_PV_USD      = zeros(nDesigns,1);
NPC_USD             = zeros(nDesigns,1);
LCOH_NPC_USD_kg     = zeros(nDesigns,1);
Annual_Revenue_USD  = zeros(nDesigns,1);
Annual_Net_Cash_USD = zeros(nDesigns,1);
ROI_percent         = zeros(nDesigns,1);
Simple_Payback_yr   = zeros(nDesigns,1);
Disc_Payback_yr     = nan(nDesigns,1);

for i = 1:nDesigns
    x_e = [Summary.PV_kW(i), Summary.BESS_kWh(i), Summary.PEM_kW(i), Summary.Tank_kg(i)];
    compCapex = par.capex .* x_e;
    compOpex  = compCapex .* par.omFr;

    Initial_CAPEX_USD(i) = sum(compCapex);
    Annual_OPEX_USD(i)   = sum(compOpex);

    repPV  = 0;
    salvPV = 0;
    repSchedule = zeros(projectLife,1);
    for c = 1:numel(x_e)
        Lc = par.life(c);
        nRep = floor((projectLife - 1) / Lc);
        for k = 1:nRep
            yr = k * Lc;
            repPV = repPV + compCapex(c) / ((1 + r_econ)^yr);
            repSchedule(yr) = repSchedule(yr) + compCapex(c);
        end
        remLife = Lc - mod(projectLife, Lc);
        if remLife == Lc, remLife = 0; end
        salvPV = salvPV + (compCapex(c) * (remLife / Lc)) / ((1 + r_econ)^projectLife);
    end
    Replacement_PV_USD(i) = repPV;
    Salvage_PV_USD(i)     = salvPV;

    opexPV = Annual_OPEX_USD(i) * PVF_proj;
    NPC_USD(i) = Initial_CAPEX_USD(i) + opexPV + repPV - salvPV;

    H2_yr = Summary.H2_kg_year(i);
    LCOH_NPC_USD_kg(i) = (NPC_USD(i) * CRF_proj) / max(H2_yr, 1e-3);

    Annual_Revenue_USD(i)  = H2_yr * H2_price;
    Annual_Net_Cash_USD(i) = Annual_Revenue_USD(i) - Annual_OPEX_USD(i);

    totalNetProfit = (Annual_Net_Cash_USD(i) * projectLife) - Initial_CAPEX_USD(i) - sum(repSchedule);
    ROI_percent(i) = 100 * totalNetProfit / (Initial_CAPEX_USD(i) + sum(repSchedule));

    if Annual_Net_Cash_USD(i) > 0
        Simple_Payback_yr(i) = Initial_CAPEX_USD(i) / Annual_Net_Cash_USD(i);
    else
        Simple_Payback_yr(i) = inf;
    end

    cumDiscCF = -Initial_CAPEX_USD(i);
    for yr = 1:projectLife
        cf = Annual_Net_Cash_USD(i) - repSchedule(yr);
        cumDiscCF = cumDiscCF + cf / ((1 + r_econ)^yr);
        if cumDiscCF >= 0 && isnan(Disc_Payback_yr(i))
            Disc_Payback_yr(i) = yr;
        end
    end
end

Economic_Table = table(Summary.Design, Summary.H2_kg_year, ...
    Initial_CAPEX_USD, Annual_OPEX_USD, Replacement_PV_USD, NPC_USD, ...
    LCOH_NPC_USD_kg, Annual_Revenue_USD, ROI_percent, ...
    Simple_Payback_yr, Disc_Payback_yr, ...
    'VariableNames',{'Design','H2_kg_year','Initial_CAPEX_USD', ...
    'Annual_OPEX_USD','Replacement_PV_USD','NPC_USD','LCOH_NPC_USD_kg', ...
    'Annual_Revenue_USD','ROI_percent','Simple_Payback_yr','Disc_Payback_yr'});
fprintf('\n========== STEP 13: ECONOMIC ANALYSIS (H2 Price = $%.2f/kg) ==========\n',H2_price);
disp(Economic_Table);

%% PROPOSED (COMPROMISE) vs BASELINE IMPROVEMENT SUMMARY
iProp = 1; iBase = 6;
Metric = {'LCOH (USD/kg)'; 'Annual H2 (kg/year)'; 'Curtailment (%)'; ...
          'LPSP (%)'; 'Lifetime ROI (%)'; 'Simple Payback (yr)'};
Baseline_Val = [Summary.LCOH_USD_kg(iBase); Summary.H2_kg_year(iBase); ...
    Summary.Curtail_percent(iBase); Summary.LPSP_percent(iBase); ...
    ROI_percent(iBase); Simple_Payback_yr(iBase)];
Proposed_Val = [Summary.LCOH_USD_kg(iProp); Summary.H2_kg_year(iProp); ...
    Summary.Curtail_percent(iProp); Summary.LPSP_percent(iProp); ...
    ROI_percent(iProp); Simple_Payback_yr(iProp)];
Improvement = {
    sprintf('%.1f%% lower', 100*(Baseline_Val(1)-Proposed_Val(1))/Baseline_Val(1));
    sprintf('+%.1f%% higher', 100*(Proposed_Val(2)-Baseline_Val(2))/Baseline_Val(2));
    sprintf('%.1f%% lower', 100*(Baseline_Val(3)-Proposed_Val(3))/max(Baseline_Val(3),1e-6));
    sprintf('%.2f%% (maintained)', Proposed_Val(4));
    sprintf('+%.1f pp higher', Proposed_Val(5)-Baseline_Val(5));
    sprintf('%.1f%% faster', 100*(Baseline_Val(6)-Proposed_Val(6))/Baseline_Val(6))};
Proposed_vs_Baseline = table(Metric, Baseline_Val, Proposed_Val, Improvement);
fprintf('\n========== PROPOSED AW-MO-SFOA vs BASELINE ==========\n');
disp(Proposed_vs_Baseline);

save(fullfile(resultFolder,'Economic_Analysis_Results.mat'),'Economic_Table','H2_price','projectLife');
excelFile = fullfile(resultFolder,'Economic_Analysis_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(Economic_Table,excelFile,'Sheet','Economic_Summary');

%% STEP 14A: SENSITIVITY ANALYSIS
factors    = [0.80, 0.90, 1.00, 1.10, 1.20];
paramNames = {'PV Yield (GHI)', 'PV CAPEX', 'BESS CAPEX', 'PEM CAPEX', ...
              'PEM SEC', 'Discount Rate'};
nP = numel(paramNames);
nF = numel(factors);

LCOH_mat    = zeros(nP,nF);
H2_mat      = zeros(nP,nF);
LPSP_mat    = zeros(nP,nF);
Curtail_mat = zeros(nP,nF);

for p = 1:nP
    for f = 1:nF
        par_s = par;
        val = factors(f);
        switch p
            case 1, par_s.pvUnit = par.pvUnit * val;
            case 2, par_s.capex(1) = par.capex(1) * val;
            case 3, par_s.capex(2) = par.capex(2) * val;
            case 4, par_s.capex(3) = par.capex(3) * val;
            case 5, par_s.SEC = par.SEC * val;
            case 6, par_s.rate = par.rate * val;
        end
        [F_s, ~] = evaluate(Xopt, par_s);
        LCOH_mat(p,f)    = F_s(1);
        H2_mat(p,f)      = -F_s(2);
        LPSP_mat(p,f)    = F_s(3);
        Curtail_mat(p,f) = F_s(4);
    end
end

LCOH_base = LCOH_mat(1,3);
Low_LCOH  = LCOH_mat(:,1);
High_LCOH = LCOH_mat(:,5);
Swing_USD = abs(High_LCOH - Low_LCOH);

Sensitivity_Table = table(paramNames', Low_LCOH, repmat(LCOH_base,nP,1), ...
    High_LCOH, Swing_USD, H2_mat(:,1), H2_mat(:,5), ...
    'VariableNames',{'Parameter','LCOH_at_minus20pct','LCOH_Baseline', ...
    'LCOH_at_plus20pct','LCOH_Swing_USD_kg','H2_at_minus20pct','H2_at_plus20pct'});
fprintf('\n========== STEP 14A: SENSITIVITY ANALYSIS (Compromise Design) ==========\n');
disp(Sensitivity_Table);

save(fullfile(resultFolder,'Sensitivity_Results.mat'),'Sensitivity_Table','factors','LCOH_mat','H2_mat','LPSP_mat','Curtail_mat');
excelFile = fullfile(resultFolder,'Sensitivity_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(Sensitivity_Table,excelFile,'Sheet','Sensitivity');

%% STEP 14B: ALGORITHM COMPARISON ANALYSIS
rng(42); tic;
[AX_sfoa, AF_sfoa, histSFOA] = run_original_sfoa(nPop, maxIter, lb, ub, par);
t_sfoa = toc;

rng(42); tic;
[AX_mopso, AF_mopso] = run_mopso(nPop, maxIter, archiveMax, lb, ub, par);
t_mopso = toc;

rng(42); tic;
[AX_mogwo, AF_mogwo] = run_mogwo(nPop, maxIter, archiveMax, lb, ub, par);
t_mogwo = toc;

% Repeated runs (5 seeds) for statistical boxplot, mean, and std
nRuns = 5;
LCOH_runs = zeros(nRuns,4);
for rIdx = 1:nRuns
    sSeed = 40 + rIdx;
    rng(sSeed); [~, f_r1] = run_original_sfoa(nPop, maxIter, lb, ub, par);
    rng(sSeed); [~, f_r2] = run_mopso(nPop, maxIter, archiveMax, lb, ub, par);
    rng(sSeed); [~, f_r3] = run_mogwo(nPop, maxIter, archiveMax, lb, ub, par);
    LCOH_runs(rIdx,1) = min(f_r1(:,1));
    LCOH_runs(rIdx,2) = min(f_r2(:,1));
    LCOH_runs(rIdx,3) = min(f_r3(:,1));
    if rIdx == 2
        LCOH_runs(rIdx,4) = min(AF(:,1));
    else
        rng(sSeed); [~, f_r4] = run_awmosfoa_quick(nPop, maxIter, archiveMax, lb, ub, par);
        LCOH_runs(rIdx,4) = min(f_r4(:,1));
    end
end

allF = [AF_sfoa; AF_mopso; AF_mogwo; AF];
fMin_c = min(allF,[],1);
fMax_c = max(allF,[],1);
[~, PF_ref] = updateArchive(zeros(size(allF,1),D), allF, zeros(size(allF,1),1), 200);

algNames = {'Original SFOA'; 'MOPSO'; 'MOGWO'; 'Proposed AW-MO-SFOA'};
fronts   = {AF_sfoa, AF_mopso, AF_mogwo, AF};
times    = [t_sfoa; t_mopso; t_mogwo; t_awmosfoa];

Pareto_Count = zeros(4,1);
Best_LCOH    = zeros(4,1);
Max_H2_kg_yr = zeros(4,1);
Min_LPSP     = zeros(4,1);
Min_Curtail  = zeros(4,1);
Spacing      = zeros(4,1);
Hypervolume  = zeros(4,1);
IGD_vals     = zeros(4,1);

for a = 1:4
    F_a = fronts{a};
    Pareto_Count(a) = size(F_a,1);
    Best_LCOH(a)    = min(F_a(:,1));
    Max_H2_kg_yr(a) = max(-F_a(:,2));
    Min_LPSP(a)     = min(F_a(:,3));
    Min_Curtail(a)  = min(F_a(:,4));
    Spacing(a)      = calcSpacing(F_a, fMin_c, fMax_c);
    Hypervolume(a)  = calcHypervolume(F_a, fMin_c, fMax_c);
    IGD_vals(a)     = calcIGD(F_a, PF_ref, fMin_c, fMax_c);
end

Comparison_Table = table(algNames, Pareto_Count, Best_LCOH, Max_H2_kg_yr, ...
    Min_LPSP, Min_Curtail, Spacing, Hypervolume, IGD_vals, times, ...
    'VariableNames',{'Algorithm','Pareto_Solutions','Best_LCOH_USD_kg', ...
    'Max_H2_kg_year','Min_LPSP_percent','Min_Curtail_percent', ...
    'Spacing','Hypervolume','IGD','Runtime_s'});
fprintf('\n========== STEP 14B: ALGORITHM COMPARISON ==========\n');
disp(Comparison_Table);

save(fullfile(resultFolder,'Algorithm_Comparison_Results.mat'), ...
    'Comparison_Table','AX_sfoa','AF_sfoa','AX_mopso','AF_mopso', ...
    'AX_mogwo','AF_mogwo','AX','AF','LCOH_runs','histSFOA');
excelFile = fullfile(resultFolder,'Algorithm_Comparison_Results.xlsx');
if isfile(excelFile), delete(excelFile); end
writetable(Comparison_Table,excelFile,'Sheet','Comparison');

%% STEP 15: CONSOLIDATED 5 RESEARCH TABLES AND 18 PUBLICATION FIGURES
D_pre = load(fullfile(datasetFolder,'Preprocessed_Data.mat'),'Clean_Data');
PV_r  = load(fullfile(resultFolder,'PV_Results.mat'));
EMS_r = load(fullfile(resultFolder,'EMS_Results.mat'),'Baseline','par');
Clean_Tbl = D_pre.Clean_Data;
H_ems = EMS_r.Baseline.Hourly;

% --- TABLE 1: Technical Specifications and Operating Parameters ---
Table_1 = table( ...
    {'Agrivoltaic PV';'Agrivoltaic PV';'Agrivoltaic PV';'Agrivoltaic PV'; ...
     'BESS';'BESS';'BESS';'BESS';'BESS'; ...
     'PEM electrolyzer';'PEM electrolyzer';'PEM electrolyzer'; ...
     'Hydrogen storage';'Hydrogen storage'}, ...
    {'Rated capacity';'Module efficiency';'Derating factor';'Shading factor'; ...
     'Energy capacity';'Minimum SOC';'Maximum SOC';'Charge efficiency';'Discharge efficiency'; ...
     'Rated capacity';'Minimum load';'Specific energy consumption'; ...
     'Maximum capacity';'Initial inventory'}, ...
    {'kW';'%';'-';'-';'kWh';'%';'%';'%';'%';'kW';'%';'kWh/kg';'kg';'kg'}, ...
    [getP('PV_Rated_Capacity'); 100*getP('PV_Module_Efficiency'); getP('PV_Derating_Factor'); getP('PV_Shading_Factor'); ...
     getP('BESS_Capacity'); 100*getP('BESS_SOC_Min'); 100*getP('BESS_SOC_Max'); 100*getP('BESS_Charge_Efficiency'); 100*getP('BESS_Discharge_Efficiency'); ...
     getP('PEM_Rated_Power'); 100*getP('PEM_Minimum_Load_Fraction'); getP('PEM_SEC'); ...
     getP('H2_Tank_Max_Capacity'); getP('H2_Tank_Initial_Inventory')], ...
    'VariableNames',{'Component','Parameter','Unit','Value'});

% --- TABLE 2: Energy Management and Component Performance Results (Baseline EMS) ---
bessRTE = 100 * sum(H_ems.P_dis) / max(sum(H_ems.P_ch), 1e-6);
Table_2 = table( ...
    {'Annual PV energy generation';'Annual agricultural energy demand'; ...
     'Annual BESS charging energy';'Annual BESS discharging energy'; ...
     'Average battery SOC';'BESS round-trip efficiency'; ...
     'Annual PEM energy consumption';'Annual hydrogen production'; ...
     'Annual hydrogen demand';'Hydrogen demand satisfaction'; ...
     'Renewable energy curtailment'}, ...
    {'kWh/year';'kWh/year';'kWh/year';'kWh/year';'%';'%';'kWh/year';'kg/year';'kg/year';'%';'kWh/year'}, ...
    [sum(H_ems.P_PV); sum(H_ems.P_load); sum(H_ems.P_ch); sum(H_ems.P_dis); ...
     mean(H_ems.SOC); bessRTE; sum(H_ems.P_el); sum(H_ems.H_prod); ...
     sum(H_ems.H_dem); EMS_r.Baseline.H2_satisfaction; sum(H_ems.P_curt)], ...
    'VariableNames',{'Parameter','Unit','Result'});

% --- TABLE 3: Optimal Component Sizing & Multi-Objective Comparison ---
selDesigns = [AX_sfoa; ...
              AX_mopso(bestCompIdx(AF_mopso),:); ...
              AX_mogwo(bestCompIdx(AF_mogwo),:); ...
              Xopt];
selObj = [AF_sfoa; ...
          AF_mopso(bestCompIdx(AF_mopso),:); ...
          AF_mogwo(bestCompIdx(AF_mogwo),:); ...
          AF(iBest,:)];
Table_3 = table(algNames, selDesigns(:,1), selDesigns(:,2), selDesigns(:,3), selDesigns(:,4), ...
    selObj(:,1), -selObj(:,2), selObj(:,3), selObj(:,4), ...
    'VariableNames',{'Algorithm','Optimal_PV_kW','BESS_kWh','PEM_kW','H2_Storage_kg', ...
    'LCOH_USD_kg','Annual_H2_kg','LPSP_percent','Curtailment_percent'});

% --- TABLE 4: Techno-Economic Assessment of the Optimized (Compromise) System ---
xComp = Xopt;
compCapexVec = par.capex .* xComp;
pvRepVec = zeros(1,4);
for cIdx = 1:4
    Lc = par.life(cIdx);
    for kRep = 1:floor((projectLife-1)/Lc)
        pvRepVec(cIdx) = pvRepVec(cIdx) + compCapexVec(cIdx)/((1+r_econ)^(kRep*Lc));
    end
end
Table_4 = table( ...
    {'Initial capital investment (CAPEX)';'Annual operating cost (OPEX)'; ...
     'PV replacement cost (PV)';'BESS replacement cost (PV)'; ...
     'PEM replacement cost (PV)';'Hydrogen storage cost (CAPEX)'; ...
     'Net Present Cost (NPC)';'Levelized Cost of Hydrogen (LCOH)'; ...
     'Annual hydrogen revenue';'Return on Investment (ROI)';'Payback period (Simple)'}, ...
    {'USD';'USD/year';'USD';'USD';'USD';'USD';'USD';'USD/kg';'USD/year';'%';'Years'}, ...
    [Economic_Table.Initial_CAPEX_USD(1); Economic_Table.Annual_OPEX_USD(1); ...
     pvRepVec(1); pvRepVec(2); pvRepVec(3); compCapexVec(4); ...
     Economic_Table.NPC_USD(1); Economic_Table.LCOH_NPC_USD_kg(1); ...
     Economic_Table.Annual_Revenue_USD(1); Economic_Table.ROI_percent(1); ...
     Economic_Table.Simple_Payback_yr(1)], ...
    'VariableNames',{'Economic_Parameter','Unit','Optimized_Result'});

% --- TABLE 5: Reliability, Sensitivity and Statistical Performance Evaluation ---
solarSwingPct = 100 * Sensitivity_Table.LCOH_Swing_USD_kg(1) / LCOH_base;
compCostSwingPct = 100 * max(Sensitivity_Table.LCOH_Swing_USD_kg([2 3 4])) / LCOH_base;
par_loadHi = par; par_loadHi.load = 1.2*par.load; [F_lHi,~] = evaluate(Xopt, par_loadHi);
par_loadLo = par; par_loadLo.load = 0.8*par.load; [F_lLo,~] = evaluate(Xopt, par_loadLo);
loadSwingPct = 100 * abs(F_lHi(1) - F_lLo(1)) / LCOH_base;

Table_5 = table( ...
    {'Reliability';'Reliability';'Reliability';'Reliability'; ...
     'Sensitivity';'Sensitivity';'Sensitivity'; ...
     'Optimization';'Optimization';'Optimization';'Optimization';'Optimization'}, ...
    {'Loss of Power Supply Probability (LPSP)';'Agricultural load satisfaction'; ...
     'Hydrogen demand satisfaction';'Renewable energy curtailment'; ...
     'LCOH variation under solar changes (+/-20%)';'LCOH variation under load changes (+/-20%)'; ...
     'LCOH variation under component cost changes (+/-20%)'; ...
     'Mean best LCOH (AW-MO-SFOA)';'Std dev best LCOH (AW-MO-SFOA)'; ...
     'Hypervolume (HV)';'Inverted Generational Distance (IGD)';'Execution time'}, ...
    {'%';'%';'%';'%';'%';'%';'%';'USD/kg';'USD/kg';'-';'-';'Seconds'}, ...
    [Summary.LPSP_percent(1); 100 - Summary.LPSP_percent(1); 100; Summary.Curtail_percent(1); ...
     solarSwingPct; loadSwingPct; compCostSwingPct; ...
     mean(LCOH_runs(:,4)); std(LCOH_runs(:,4)); ...
     Hypervolume(4); IGD_vals(4); t_awmosfoa], ...
    'VariableNames',{'Category','Parameter','Unit','Result'});

fprintf('\n========== TABLE 1: TECHNICAL SPECIFICATIONS ==========\n'); disp(Table_1);
fprintf('\n========== TABLE 2: ENERGY MANAGEMENT PERFORMANCE ==========\n'); disp(Table_2);
fprintf('\n========== TABLE 3: OPTIMAL SIZING & ALGORITHM COMPARISON ==========\n'); disp(Table_3);
fprintf('\n========== TABLE 4: TECHNO-ECONOMIC ASSESSMENT ==========\n'); disp(Table_4);
fprintf('\n========== TABLE 5: RELIABILITY, SENSITIVITY & STATISTICS ==========\n'); disp(Table_5);

tableExcel = fullfile(resultFolder,'Consolidated_5_Tables.xlsx');
if isfile(tableExcel), delete(tableExcel); end
writetable(Table_1,tableExcel,'Sheet','Table_1_Specs');
writetable(Table_2,tableExcel,'Sheet','Table_2_EMS');
writetable(Table_3,tableExcel,'Sheet','Table_3_Sizing');
writetable(Table_4,tableExcel,'Sheet','Table_4_Economics');
writetable(Table_5,tableExcel,'Sheet','Table_5_Rel_Sens_Opt');

% --- 18 SEPARATE PUBLICATION FIGURES (Times New Roman, 18pt, Bold, No Grid, 1000 DPI) ---
figFolder = fullfile(resultFolder,'Figures');
if ~isfolder(figFolder), mkdir(figFolder); end

makePubFig = @(name) figure('Name',name,'NumberTitle','off','WindowStyle','normal', ...
    'Color','w','Units','inches','Position',[0.6 0.6 12.5 7.0]);
styleAx = @(ax) set(ax,'FontName','Times New Roman','FontSize',18, ...
    'FontWeight','bold','LineWidth',1.5,'Box','on','XGrid','off','YGrid','off','ZGrid','off', ...
    'XTickLabelRotation',0);

t_all = Clean_Tbl.Timestamp;
wk = t_all >= datetime(2025,3,1) & t_all < datetime(2025,3,8);
d3 = t_all >= datetime(2025,3,1) & t_all < datetime(2025,3,4);
t_wk = t_all(wk);

% Figure 1: Agrivoltaic PV Power Generation Profile
f1 = makePubFig('Figure 1 - Agrivoltaic PV Power Generation Profile');
plot(t_wk, H_ems.P_PV(wk), 'Color', [0.85 0.33 0.10], 'LineWidth', 2.2);
xlabel('Date (Representative Week)'); ylabel('PV Power (kW)');
title('Agrivoltaic PV Power Generation Profile');
styleAx(gca);

% Figure 2: Solar Irradiance, Ambient Temperature and PV Power Relationship
f2 = makePubFig('Figure 2 - Solar Irradiance, Ambient Temperature and PV Power');
yyaxis left;
plot(t_all(d3), Clean_Tbl.GHI_W_m2(d3), 'Color', [0.93 0.69 0.13], 'LineWidth', 2.2);
ylabel('GHI (W/m^2)');
yyaxis right;
plot(t_all(d3), Clean_Tbl.Ambient_Temperature_C(d3), '--', 'Color', [0.49 0.18 0.56], 'LineWidth', 2.0); hold on;
plot(t_all(d3), H_ems.P_PV(d3), '-', 'Color', [0.00 0.45 0.74], 'LineWidth', 2.2);
ylabel('Temperature (C) / PV Power (kW)');
xlabel('Date (72-Hour Window)');
title('Solar Irradiance, Ambient Temperature and PV Power');
legend('GHI','Ambient Temp','PV Power','Location','best');
styleAx(gca);

% Figure 3: Agrivoltaic Shading Impact on PV Energy Generation (Bar + values)
f3 = makePubFig('Figure 3 - Agrivoltaic Shading Impact on PV Energy');
gcrLabels = categorical({'20% GCR','30% GCR','35% GCR (Base)','40% GCR','50% GCR'});
gcrLabels = reordercats(gcrLabels,{'20% GCR','30% GCR','35% GCR (Base)','40% GCR','50% GCR'});
shadeFactors = [0.95, 0.92, 0.90, 0.86, 0.80];
pvShadeEnergy = (sum(H_ems.P_PV) / 0.90) * shadeFactors / 1000;
b3 = bar(gcrLabels, pvShadeEnergy, 0.55, 'FaceColor', [0.18 0.55 0.34]);
addBarLabels(b3, '%.1f');
ylim([0 1.18*max(pvShadeEnergy)]);
xlabel('Agrivoltaic Ground Coverage Scenario'); ylabel('Annual PV Energy (MWh/year)');
title('Agrivoltaic Shading Impact on PV Energy Generation');
styleAx(gca);

% Figure 4: Daily Energy Generation and Consumption Profile
f4 = makePubFig('Figure 4 - Daily Energy Generation and Consumption Profile');
plot(t_wk, H_ems.P_PV(wk),   'Color', [0.93 0.69 0.13], 'LineWidth', 2.2); hold on;
plot(t_wk, H_ems.P_load(wk), 'Color', [0.00 0.45 0.74], 'LineWidth', 2.2);
plot(t_wk, H_ems.P_ch(wk) - H_ems.P_dis(wk), 'Color', [0.47 0.67 0.19], 'LineWidth', 2.0);
plot(t_wk, H_ems.P_el(wk),   'Color', [0.64 0.08 0.18], 'LineWidth', 2.0);
xlabel('Date (Representative Week)'); ylabel('Power (kW)');
title('Daily Energy Generation and Consumption Profile');
legend('PV Generation','Agricultural Load','Net BESS Power','PEM Consumption','Location','best');
styleAx(gca);

% Figure 5: BESS State of Charge (SOC) Profile
f5 = makePubFig('Figure 5 - BESS State of Charge (SOC) Profile');
plot(t_all, H_ems.SOC, 'Color', [0.00 0.50 0.50], 'LineWidth', 1.8); hold on;
yline(100*getP('BESS_SOC_Min'), '--', 'Color', [0.85 0.10 0.10], 'LineWidth', 2.0);
yline(100*getP('BESS_SOC_Max'), '--', 'Color', [0.10 0.55 0.10], 'LineWidth', 2.0);
ylim([0 105]);
xlabel('Date (Year 2025)'); ylabel('Battery SOC (%)');
title('BESS State of Charge (SOC) Profile');
legend('Battery SOC','SOC Min (20%)','SOC Max (90%)','Location','best');
styleAx(gca);

% Figure 6: BESS Charging and Discharging Power Profile
f6 = makePubFig('Figure 6 - BESS Charging and Discharging Power Profile');
plot(t_wk, H_ems.P_ch(wk),  'Color', [0.12 0.47 0.71], 'LineWidth', 2.2); hold on;
plot(t_wk, -H_ems.P_dis(wk),'Color', [0.84 0.15 0.16], 'LineWidth', 2.2);
yline(0, 'k-', 'LineWidth', 1.0);
xlabel('Date (Representative Week)'); ylabel('BESS Power (+Charge / -Discharge, kW)');
title('BESS Charging and Discharging Power Profile');
legend('Charging Power','Discharging Power','Location','best');
styleAx(gca);

% Figure 7: Off-Grid Energy Management and Power Balance
f7 = makePubFig('Figure 7 - Off-Grid Energy Management and Power Balance');
ar7 = area(t_wk, [H_ems.P_load(wk)-H_ems.P_unmet(wk), H_ems.P_ch(wk), H_ems.P_el(wk), H_ems.P_curt(wk)]);
ar7(1).FaceColor = [0.20 0.63 0.17];
ar7(2).FaceColor = [0.12 0.47 0.71];
ar7(3).FaceColor = [0.58 0.40 0.74];
ar7(4).FaceColor = [0.90 0.62 0.00];
xlabel('Date (Representative Week)'); ylabel('Power Allocation (kW)');
title('Off-Grid Energy Management and Power Balance');
legend('Farm Load Served','BESS Charge','PEM Electrolyzer','Curtailed PV','Location','best');
styleAx(gca);

% Figure 8: Monthly and Cumulative Hydrogen Production Profile (Bar + values + Line)
f8 = makePubFig('Figure 8 - Monthly and Cumulative Hydrogen Production Profile');
mIdx = month(t_all);
h2Month = accumarray(mIdx, H_ems.H_prod);
yyaxis left;
b8 = bar(1:12, h2Month, 0.6, 'FaceColor', [0.00 0.45 0.74]);
addBarLabels(b8, '%.1f');
ylim([0 1.25*max(h2Month)]);
ylabel('Monthly H2 Production (kg)');
yyaxis right;
plot(1:12, cumsum(h2Month), '-o', 'Color', [0.85 0.33 0.10], 'LineWidth', 2.4, 'MarkerSize', 7);
ylabel('Cumulative H2 Production (kg)');
xlabel('Month (2025)');
title('Monthly and Cumulative Hydrogen Production Profile');
styleAx(gca);

% Figure 9: Annual Hydrogen Production at Different PEM Capacities (Bar + values)
f9 = makePubFig('Figure 9 - Annual H2 Production vs PEM Capacity');
pemCaps = [10 20 30 40 50 60 70 80];
h2ByPem = zeros(size(pemCaps));
for ip = 1:numel(pemCaps)
    xTmp = [Xopt(1), Xopt(2), pemCaps(ip), max(Xopt(4), par.tankBufferHours*pemCaps(ip)/par.SEC)];
    [Ft,~] = evaluate(xTmp, par);
    h2ByPem(ip) = -Ft(2);
end
b9 = bar(categorical(string(pemCaps)), h2ByPem, 0.58, 'FaceColor', [0.49 0.18 0.56]);
addBarLabels(b9, '%.0f');
ylim([0 1.18*max(h2ByPem)]);
xlabel('PEM Electrolyzer Rated Capacity (kW)'); ylabel('Annual H2 Production (kg/year)');
title('Annual Hydrogen Production at Different PEM Capacities');
styleAx(gca);

% Figure 10: Hydrogen Storage Inventory and Demand Profile
f10 = makePubFig('Figure 10 - Hydrogen Storage Inventory and Demand Profile');
yyaxis left;
plot(t_wk, H_ems.Inventory(wk), 'Color', [0.00 0.55 0.45], 'LineWidth', 2.4);
ylabel('Tank Inventory (kg)');
yyaxis right;
stairs(t_wk, H_ems.H_prod(wk), 'Color', [0.12 0.47 0.71], 'LineWidth', 2.0); hold on;
stairs(t_wk, H_ems.H_dem(wk), '--', 'Color', [0.85 0.33 0.10], 'LineWidth', 2.0);
ylabel('H2 Flow (kg/h)');
xlabel('Date (Representative Week)');
title('Hydrogen Storage Inventory and Demand Profile');
legend('Tank Inventory','H2 Production','H2 Demand','Location','best');
styleAx(gca);

% Figure 11: Convergence Curve of SFOA and AW-MO-SFOA
f11 = makePubFig('Figure 11 - Convergence Curve of SFOA and AW-MO-SFOA');
plot(1:maxIter, histSFOA, '--', 'Color', [0.35 0.35 0.35], 'LineWidth', 2.4); hold on;
plot(1:maxIter, histBest(:,1), '-', 'Color', [0.85 0.10 0.10], 'LineWidth', 2.6);
xlabel('Iteration'); ylabel('Best LCOH (USD/kg)');
title('Convergence Curve of SFOA and AW-MO-SFOA');
legend('Original SFOA','Proposed AW-MO-SFOA','Location','best');
styleAx(gca);

% Figure 12: Pareto-Optimal Front of AW-MO-SFOA
f12 = makePubFig('Figure 12 - Pareto-Optimal Front of AW-MO-SFOA');
scatter3(AF(:,1), -AF(:,2), AF(:,4), 60, AF(:,3), 'filled'); hold on;
plot3(AF(iBest,1), -AF(iBest,2), AF(iBest,4), 'rp', 'MarkerSize', 18, 'MarkerFaceColor', 'r');
cb = colorbar; cb.Label.String = 'LPSP (%)'; cb.Label.FontWeight = 'bold';
xlabel('LCOH (USD/kg)'); ylabel('Annual H2 (kg/year)'); zlabel('Curtailment (%)');
title('Pareto-Optimal Front of AW-MO-SFOA');
legend('Pareto Solutions','Compromise Solution','Location','best');
styleAx(gca);

% Figure 13: Statistical Distribution of Optimization Performance (Boxplot)
f13 = makePubFig('Figure 13 - Statistical Distribution of Optimization Performance');
boxplot(LCOH_runs, 'Labels', {'Original SFOA','MOPSO','MOGWO','AW-MO-SFOA'}, 'Colors', [0.12 0.47 0.71]);
set(findobj(gca,'type','line'),'LineWidth',2.0);
xlabel('Optimization Algorithm'); ylabel('Best LCOH Across Runs (USD/kg)');
title('Statistical Distribution of Optimization Performance');
styleAx(gca);

% Figure 14: Multi-Objective Optimization Quality Comparison (HV & IGD)
f14 = makePubFig('Figure 14 - Multi-Objective Optimization Quality Comparison');
algCat = reordercats(categorical(algNames), algNames);
yyaxis left;
plot(algCat, Hypervolume, '-o', 'Color', [0.00 0.45 0.74], 'LineWidth', 2.5, 'MarkerSize', 9, 'MarkerFaceColor', [0.00 0.45 0.74]);
ylabel('Hypervolume (Higher Better)');
yyaxis right;
plot(algCat, IGD_vals, '--s', 'Color', [0.85 0.33 0.10], 'LineWidth', 2.5, 'MarkerSize', 9, 'MarkerFaceColor', [0.85 0.33 0.10]);
ylabel('IGD (Lower Better)');
xlabel('Optimization Algorithm');
title('Multi-Objective Optimization Quality Comparison');
legend('Hypervolume','IGD','Location','best');
styleAx(gca);

% Figure 15: LCOH Comparison Among Optimization Algorithms (matches Table 3)
f15 = makePubFig('Figure 15 - LCOH Comparison Among Optimization Algorithms');
b15 = bar(algCat, Table_3.LCOH_USD_kg, 0.55, 'FaceColor', 'flat');
b15.CData = [0.45 0.45 0.45; 0.12 0.47 0.71; 0.18 0.63 0.17; 0.85 0.15 0.15];
addBarLabels(b15, '%.2f');
ylim([0 1.20*max(Table_3.LCOH_USD_kg)]);
xlabel('Optimization Algorithm'); ylabel('LCOH of Selected Solution (USD/kg)');
title('LCOH Comparison Among Optimization Algorithms');
styleAx(gca);

% Figure 16: Techno-Economic Cost Breakdown of the Optimized System (Bar + values)
f16 = makePubFig('Figure 16 - Techno-Economic Cost Breakdown of Optimized System');
costParts = [compCapexVec(1), compCapexVec(2), compCapexVec(3), compCapexVec(4), ...
             Economic_Table.Replacement_PV_USD(1), Economic_Table.Annual_OPEX_USD(1)*PVF_proj] / 1e3;
costLabels = {'PV CAPEX','BESS CAPEX','PEM CAPEX','H2 Tank','Replacement','O&M (PV)'};
costCat = reordercats(categorical(costLabels), costLabels);
barColors16 = [0.93 0.69 0.13; 0.12 0.47 0.71; 0.58 0.40 0.74; 0.00 0.55 0.45; 0.85 0.33 0.10; 0.45 0.45 0.45];
b16 = bar(costCat, costParts, 0.58, 'FaceColor', 'flat');
b16.CData = barColors16;
addBarLabels(b16, '%.1f');
ylim([0 1.18*max(costParts)]);
xlabel('Cost Component'); ylabel('Present Value Cost (Thousand USD)');
title('Techno-Economic Cost Breakdown of the Optimized System');
styleAx(gca);

% Figure 17: Sensitivity Analysis of Key System Parameters (Tornado)
f17 = makePubFig('Figure 17 - Sensitivity Analysis of Key System Parameters');
[~,ord17] = sort(Swing_USD,'ascend');
pCat17 = reordercats(categorical(paramNames(ord17)), paramNames(ord17));
barh(pCat17, [Low_LCOH(ord17)-LCOH_base, High_LCOH(ord17)-LCOH_base], 'LineWidth', 1.2);
colormap(gca, [0.12 0.47 0.71; 0.85 0.33 0.10]);
xlabel('Change in LCOH from Baseline (USD/kg)'); ylabel('System Parameter');
title('Sensitivity Analysis of Key System Parameters (+/-20%)');
legend('-20% Variation','+20% Variation','Location','best');
styleAx(gca);

% Figure 18: Reliability and Performance under Different Operating Scenarios
f18 = makePubFig('Figure 18 - Reliability and Performance Under Operating Scenarios');
scenNames = {'Low Solar (0.5x)','Moderate (0.8x)','Baseline (1.0x)','High Load (1.3x)','High Solar (1.2x)'};
scenPV    = [0.5, 0.8, 1.0, 1.0, 1.2];
scenLd    = [1.0, 1.0, 1.0, 1.3, 1.0];
scenLPSP  = zeros(1,5); scenH2Sat = zeros(1,5); scenCurt = zeros(1,5);
for isc = 1:5
    par_sc = par;
    par_sc.pvUnit = par.pvUnit * scenPV(isc);
    par_sc.load   = par.load   * scenLd(isc);
    [F_sc, v_sc] = evaluate(Xopt, par_sc);
    scenLPSP(isc) = F_sc(3);
    scenCurt(isc) = F_sc(4);
    scenH2Sat(isc) = max(0, 100 - max(0, v_sc - max(0, F_sc(3)-par.LPSP_max) - max(0, par.tankBufferHours*Xopt(3)/par.SEC - Xopt(4))));
end
scenCat = reordercats(categorical(scenNames), scenNames);
b18 = bar(scenCat, [scenLPSP(:), scenH2Sat(:), scenCurt(:)], 'grouped');
b18(1).FaceColor = [0.85 0.15 0.15];
b18(2).FaceColor = [0.18 0.63 0.17];
b18(3).FaceColor = [0.12 0.47 0.71];
for kb = 1:numel(b18)
    addBarLabels(b18(kb), '%.1f');
end
ylim([0 118]);
xlabel('Operating Scenario'); ylabel('Performance Metric (%)');
title('Reliability and Performance Under Operating Scenarios');
legend('LPSP (%)','H2 Demand Satisfaction (%)','Curtailment (%)','Location','best');
styleAx(gca);

% Save all 18 figures at 1000 DPI in Results/Figures
allFigs = [f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12 f13 f14 f15 f16 f17 f18];
for kf = 1:numel(allFigs)
    outPng = fullfile(figFolder, sprintf('Figure_%02d.png', kf));
    exportgraphics(allFigs(kf), outPng, 'Resolution', 1000);
end
fprintf('\nAll 18 figures saved at 1000 DPI in: %s\n', figFolder);

%% LOCAL FUNCTIONS
function [F,viol] = evaluate(x,par)
    Ppv = x(1); Eb = x(2); Ppem = x(3); Mmax = x(4);
    pv = Ppv*par.pvUnit;  ld = par.load;  hd = par.h2dem;
    Elo = par.socMin*Eb;  Ehi = par.socMax*Eb;
    PchMax = par.cRate*Eb; PdMax = par.dRate*Eb;
    Pmin = par.minLoad*Ppem;
    E = 0.5*Eb;  M = 0.2*Mmax;  locked = false;
    sUn = 0; sCurt = 0; sProd = 0; sSup = 0; sExp = 0;

    for k = 1:numel(ld)
        net = pv(k) - ld(k);
        pch = 0;  rest = 0;
        if net >= 0
            pch = max(0,min([net, PchMax, (Ehi - E)/par.etaC]));
            rest = net - pch;
            E = E + par.etaC*pch;
        else
            pdis = max(0,min([-net, PdMax, (E - Elo)*par.etaD]));
            sUn = sUn - net - pdis;
            E = E - pdis/par.etaD;
        end

        hLoss = par.lossFrac*M;
        stored = M - hLoss;
        if locked && M <= 0.9*Mmax, locked = false; end
        power = 0;
        if ~locked && rest >= Pmin
            power = min(rest,Ppem);
        end
        prod = power/par.SEC;
        if ~par.exportH2
            maxProd = Mmax - stored + min(hd(k),stored + prod);
            if prod > maxProd
                locked = true;
                power = maxProd*par.SEC;
                if power < Pmin, power = 0; end
                prod = power/par.SEC;
            end
        end
        sup = min(hd(k),stored + prod);
        M = stored + prod - sup;
        if M > Mmax                    % only possible in export mode
            sExp = sExp + M - Mmax;
            M = Mmax;
        end
        sCurt = sCurt + rest - power;
        sProd = sProd + prod;
        sSup = sSup + sup;
    end

    LPSP = 100*sUn/sum(ld);
    sat  = 100*sSup/sum(hd);
    curt = 100*sCurt/sum(pv);

    % Annualized cost of the whole system is charged to hydrogen
    CRF = par.rate./(1 - (1 + par.rate).^(-par.life));
    cost = sum(par.capex.*x.*(CRF + par.omFr));
    if par.exportH2
        useful = sProd;                % matches H2_kg_year in export mode
        minTank = par.tankBufferHours * (Ppem / par.SEC);
        tankViol = max(0, minTank - Mmax);
    else
        useful = sSup;                 % off-grid farm supply only
        tankViol = 0;
    end
    LCOH = cost/max(useful,1e-3);

    F = [LCOH, -sProd, LPSP, curt];
    viol = max(0,LPSP - par.LPSP_max) + max(0,par.H2sat_min - sat) + tankViol;
end

function tf = dominates(a,b)
    tf = all(a <= b) && any(a < b);
end

function [X,F,V] = updateArchive(X,F,V,nMax)
    keep = V <= min(V);               % feasible first
    X = X(keep,:); F = F(keep,:); V = V(keep);
    [~,u] = unique(round(F,8),'rows','stable');
    X = X(u,:); F = F(u,:); V = V(u);
    n = size(F,1);
    nd = true(n,1);
    for i = 1:n
        nd(i) = ~any(all(F <= F(i,:),2) & any(F < F(i,:),2));
    end
    X = X(nd,:); F = F(nd,:); V = V(nd);
    while size(F,1) > nMax
        [~,worst] = min(crowding(F));
        X(worst,:) = []; F(worst,:) = []; V(worst) = [];
    end
end

function d = crowding(F)
    [n,m] = size(F);
    d = zeros(n,1);
    for j = 1:m
        [v,order] = sort(F(:,j));
        d(order(1)) = inf;  d(order(end)) = inf;
        r = v(end) - v(1);
        if r > 0 && n > 2
            d(order(2:end-1)) = d(order(2:end-1)) + (v(3:end) - v(1:end-2))/r;
        end
    end
end

function [Xbest, Fbest, histSFOA] = run_original_sfoa(nPop, maxIter, lb, ub, par)
    D = numel(lb); GP = 0.5;
    histSFOA = zeros(maxIter,1);
    X = lb + rand(nPop,D).*(ub - lb);
    F = zeros(nPop,4); V = zeros(nPop,1);
    for i = 1:nPop, [F(i,:),V(i)] = evaluate(X(i,:),par); end
    w = 0.25*ones(1,4);
    fmin = min(F,[],1); fr = max(F,[],1) - fmin; fr(fr==0) = 1;
    score = ((F - fmin)./fr)*w' + 1e3*V;
    [~,b] = min(score); Xbest = X(b,:); Fbest = F(b,:); Vbest = V(b);

    for T = 1:maxIter
        theta = (pi/2)*(T/maxIter);
        Et = ((maxIter - T)/maxIter)*cos(theta);
        explore = rand > GP;
        Xnew = X;
        if explore
            for i = 1:nPop
                k = randperm(nPop,2); p = randi(D);
                y = Et*X(i,p) + (2*rand-1)*(X(k(1),p)-X(i,p)) + (2*rand-1)*(X(k(2),p)-X(i,p));
                Xnew(i,p) = min(max(y,lb(p)),ub(p));
            end
        else
            dm = Xbest - X(randperm(nPop,5),:);
            for i = 1:nPop
                j = randperm(5,2);
                y = X(i,:) + rand*dm(j(1),:) + rand*dm(j(2),:);
                if i == nPop, y = exp(-T*nPop/maxIter)*X(i,:); end
                Xnew(i,:) = min(max(y,lb),ub);
            end
        end
        for i = 1:nPop
            [fn,vn] = evaluate(Xnew(i,:),par);
            sNew = ((fn - fmin)./fr)*w' + 1e3*vn;
            sOld = ((F(i,:) - fmin)./fr)*w' + 1e3*V(i);
            if sNew <= sOld
                X(i,:) = Xnew(i,:); F(i,:) = fn; V(i) = vn;
                if vn <= Vbest && sNew < ((Fbest - fmin)./fr)*w' + 1e3*Vbest
                    Xbest = Xnew(i,:); Fbest = fn; Vbest = vn;
                end
            end
        end
        histSFOA(T) = Fbest(1);
    end
end

function [AX, AF] = run_mopso(nPop, maxIter, archiveMax, lb, ub, par)
    D = numel(lb);
    X = lb + rand(nPop,D).*(ub - lb);
    Vel = zeros(nPop,D);
    Pbest = X; PF = zeros(nPop,4); PV = zeros(nPop,1);
    for i = 1:nPop, [PF(i,:),PV(i)] = evaluate(X(i,:),par); end
    [AX,AF,AV] = updateArchive(X,PF,PV,archiveMax);

    for T = 1:maxIter
        w = 0.7 - 0.3*(T/maxIter);
        c1 = 1.5; c2 = 1.5;
        [~,ord] = sort(crowding(AF),'descend');
        F_cur = zeros(nPop,4); V_cur = zeros(nPop,1);
        for i = 1:nPop
            gIdx = ord(randi(min(5,numel(ord))));
            Vel(i,:) = w*Vel(i,:) + c1*rand*(Pbest(i,:)-X(i,:)) + c2*rand*(AX(gIdx,:)-X(i,:));
            X(i,:) = min(max(X(i,:) + Vel(i,:), lb), ub);
            [fn,vn] = evaluate(X(i,:),par);
            F_cur(i,:) = fn; V_cur(i) = vn;
            if vn < PV(i) || (vn == PV(i) && dominates(fn,PF(i,:)))
                Pbest(i,:) = X(i,:); PF(i,:) = fn; PV(i) = vn;
            end
        end
        [AX,AF,AV] = updateArchive([AX;X],[AF;F_cur],[AV;V_cur],archiveMax);
    end
end

function [AX, AF] = run_mogwo(nPop, maxIter, archiveMax, lb, ub, par)
    D = numel(lb);
    X = lb + rand(nPop,D).*(ub - lb);
    F = zeros(nPop,4); V = zeros(nPop,1);
    for i = 1:nPop, [F(i,:),V(i)] = evaluate(X(i,:),par); end
    [AX,AF,AV] = updateArchive(X,F,V,archiveMax);

    for T = 1:maxIter
        a = 2 - 2*(T/maxIter);
        [~,ord] = sort(crowding(AF),'descend');
        Xalpha = AX(ord(1),:);
        Xbeta  = AX(ord(min(2,numel(ord))),:);
        Xdelta = AX(ord(min(3,numel(ord))),:);
        for i = 1:nPop
            X1 = Xalpha - (2*a*rand(1,D)-a).*abs(2*rand(1,D).*Xalpha - X(i,:));
            X2 = Xbeta  - (2*a*rand(1,D)-a).*abs(2*rand(1,D).*Xbeta  - X(i,:));
            X3 = Xdelta - (2*a*rand(1,D)-a).*abs(2*rand(1,D).*Xdelta - X(i,:));
            X(i,:) = min(max((X1 + X2 + X3)/3, lb), ub);
            [F(i,:),V(i)] = evaluate(X(i,:),par);
        end
        [AX,AF,AV] = updateArchive([AX;X],[AF;F],[AV;V],archiveMax);
    end
end

function sp = calcSpacing(F, fMin, fMax)
    if size(F,1) < 2, sp = 0; return; end
    r = fMax - fMin; r(r == 0) = 1;
    FN = (F - fMin)./r;
    D = pdist2(FN,FN,'cityblock');
    D(eye(size(D,1)) == 1) = inf;
    dMin = min(D,[],2);
    sp = sqrt(mean((dMin - mean(dMin)).^2));
end

function hv = calcHypervolume(F, fMin, fMax)
    r = fMax - fMin; r(r == 0) = 1;
    FN = (F - fMin)./r;
    rng(1);
    pts = 1.1 * rand(5000, size(F,2));
    dom = false(size(pts,1),1);
    for i = 1:size(FN,1)
        dom = dom | all(FN(i,:) <= pts, 2);
    end
    hv = mean(dom) * (1.1^size(F,2));
end

function igd = calcIGD(F, PF_ref, fMin, fMax)
    r = fMax - fMin; r(r == 0) = 1;
    FN = (F - fMin)./r;
    RN = (PF_ref - fMin)./r;
    D = pdist2(RN, FN);
    igd = mean(min(D, [], 2));
end

function idx = bestCompIdx(F)
    fmin = min(F,[],1); fr = max(F,[],1) - fmin; fr(fr == 0) = 1;
    FN = (F - fmin)./fr;
    compW = [0.40, 0.35, 0.15, 0.10];
    [~,idx] = min(sqrt((FN.^2) * compW'));
end

function addBarLabels(b, fmt)
    xt = b.XEndPoints;
    yt = b.YEndPoints;
    for k = 1:numel(xt)
        text(xt(k), yt(k), sprintf(fmt, yt(k)), ...
            'HorizontalAlignment','center','VerticalAlignment','bottom', ...
            'FontName','Times New Roman','FontSize',15,'FontWeight','bold');
    end
end

function [AX, AF] = run_awmosfoa_quick(nPop, maxIter, archiveMax, lb, ub, par)
    D = numel(lb); GP = 0.5;
    X = lb + rand(nPop,D).*(ub - lb);
    F = zeros(nPop,4); V = zeros(nPop,1);
    for i = 1:nPop, [F(i,:),V(i)] = evaluate(X(i,:),par); end
    [AX,AF,AV] = updateArchive(X,F,V,archiveMax);
    for T = 1:maxIter
        fmin = min(AF,[],1); frange = max(AF,[],1) - fmin; frange(frange == 0) = 1;
        AN = (AF - fmin)./frange; tau = T/maxIter;
        wRand = rand(1,4); wRand = wRand/sum(wRand);
        wData = std(AN,0,1) + eps; wData = wData/sum(wData);
        w = (1-tau)*wRand + tau*wData;
        [~,b] = min(AN*w'); Xbest = AX(b,:);
        Et = ((maxIter - T)/maxIter)*cos((pi/2)*tau);
        explore = rand > GP; Xnew = X;
        if explore
            for i = 1:nPop
                k = randperm(nPop,2); p = randi(D);
                y = X(i,p) + Et*((2*rand-1)*(X(k(1),p)-X(i,p)) + (2*rand-1)*(Xbest(p)-X(i,p)));
                Xnew(i,p) = min(max(y,lb(p)),ub(p));
            end
        else
            dm = Xbest - X(randperm(nPop,5),:);
            for i = 1:nPop
                j = randperm(5,2);
                y = X(i,:) + rand*dm(j(1),:) + rand*dm(j(2),:);
                if i == nPop, y = exp(-T*nPop/maxIter)*X(i,:); end
                Xnew(i,:) = min(max(y,lb),ub);
            end
        end
        Fn = zeros(nPop,4); Vn = zeros(nPop,1);
        for i = 1:nPop, [Fn(i,:),Vn(i)] = evaluate(Xnew(i,:),par); end
        for i = 1:nPop
            if Vn(i) < V(i) || (Vn(i) == V(i) && dominates(Fn(i,:),F(i,:)))
                X(i,:) = Xnew(i,:); F(i,:) = Fn(i,:); V(i) = Vn(i);
            end
        end
        [AX,AF,AV] = updateArchive([AX;Xnew],[AF;Fn],[AV;Vn],archiveMax);
    end
end