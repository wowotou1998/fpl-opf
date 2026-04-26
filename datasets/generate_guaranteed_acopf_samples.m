% The code generates feasible ACOPF training samples
% Modified version that GUARANTEES to generate NSamples successful samples
% The training samples represent load profiles and their corresponding
% optimal generators set-points


clearvars;
clc;
warning off;


%% define named indices into data matrices
[PQ, PV, REF, NONE, BUS_I, BUS_TYPE, PD, QD, GS, BS, BUS_AREA, VM, VA, ...
    BASE_KV, ZONE, VMAX, VMIN, LAM_P, LAM_Q, MU_VMAX, MU_VMIN] = idx_bus;

[GEN_BUS, PG, QG, QMAX, QMIN, VG, MBASE, GEN_STATUS, PMAX, PMIN, ...
    MU_PMAX, MU_PMIN, MU_QMAX, MU_QMIN, PC1, PC2, QC1MIN, QC1MAX, ...
    QC2MIN, QC2MAX, RAMP_AGC, RAMP_10, RAMP_30, RAMP_Q, APF] = idx_gen;

[F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, RATE_B, RATE_C, ...
    TAP, SHIFT, BR_STATUS, PF, QF, PT, QT, MU_SF, MU_ST, ...
    ANGMIN, ANGMAX, MU_ANGMIN, MU_ANGMAX] = idx_brch;

[PW_LINEAR, POLYNOMIAL, MODEL, STARTUP, SHUTDOWN, NCOST, COST] = idx_cost;




% Target number of successful samples - guarantee to generate this many successful samples
NSamples   = 5000;
Fluctuation = 0.2;
% define case name
% caseName = 'case57';
% caseName = 'case89'; 
% caseName = 'case118'; 
% caseName = 'case189'; 
% caseName = 'case500';


% caseList = {'case57','case118'};
caseList = {'case57','case89','case118', 'case189','case500'};
for idx  = 1:length(caseList)
    caseName = caseList{idx};
    disp(caseName);
    my_ppc = get_case(caseName);
    
    %% Make sure that all generators are online
    %    STATUS = 8
    %    my_ppc.gen(:,8) = 1;
    %
    ACTIVE_GEN_IDX_LIST = my_ppc.gen(:,8)>0;
    
    % % Voltage restriction
    % VMAX_VMIN_GAP = my_ppc.bus(:, VMAX) - my_ppc.bus(:, VMIN);
    % my_ppc.bus(:, VMIN)= my_ppc.bus(:, VMIN)+ 0.3 * VMAX_VMIN_GAP;
    % my_ppc.bus(:, VMAX)= my_ppc.bus(:, VMAX)- 0.3 * VMAX_VMIN_GAP;
    my_ppc = ext2int(my_ppc);
    Ybus = makeYbus(my_ppc);
    
    
    %% data dimensions
    nb   = size(my_ppc.bus, 1);    %% number of buses
    nl   = size(my_ppc.branch, 1); %% number of branches
    ng   = size(my_ppc.gen, 1);    %% number of dispatchable injections
    
    %% "find" func in MATLAB is to find the idx of the item that satisfy some conditions
    
    %% Data Copy
    %% bus, branch, gen, they are all matrix
    bus = my_ppc.bus;
    branch  = my_ppc.branch;
    gen = my_ppc.gen;
    
    baseMVA = my_ppc.baseMVA;
    gencost = my_ppc.gencost;
    
    %% Load base load profile
    %% PD
    %% QD
    BaseLoadP  = bus(:, PD);
    BaseLoadQ  = bus(:, QD);
    % BaseLoadPF = cos(atan(bus(:,QD)./bus(:,PD)));
    %
    % BaseLoadPF(isnan(BaseLoadPF)) = 0;
    %% nnz: non zero elements numbers
    NL = nnz(BaseLoadP>0);
    % if BaseLoadP > 0, it means this bus is the load bus
    LoadBuses = find(BaseLoadP>0);
    
    %% Generate load samples parameters
    disp('Generating load samples to ensure exact NSamples successful solutions');
    
    CorrCoeff  = 0.5;
    % MAX_PF     = 0.85;
    % MIN_PF     = 0.8;
    MaxChangeLoad = 1+Fluctuation;
    MinChangeLoad = 1-Fluctuation;
    
    
    % Initialize arrays to store successful samples
    Dem = zeros(nb, NSamples);
    Gen = zeros(ng, NSamples);
    Vol = zeros(nb, NSamples);
    Time = zeros(1, NSamples);  % record solve time
    Obj = zeros(1, NSamples);  %record optimal obj
    
    % EPS_INTERIOR = 0.01;
    EPS_INTERIOR = 0;
    
    my_ppc.bus(:, VMIN) = bus(:, VMIN) + EPS_INTERIOR;
    my_ppc.bus(:, VMAX) = bus(:, VMAX) - EPS_INTERIOR;
    
    % my_ppc.branch(:,6:8) = 0; % turn off line flow limits
    
    % 'MIPS'  MIPS, Matpower Interior Point Solver, primal/dual interior point method
    mpopt = mpoption('model','ac','opf.ac.solver','MIPS','verbose',0);
    
    % Main loop: continuously generate samples until NSamples successful samples are obtained
    success_count = 0;
    total_attempts = 0;
    max_attempts = NSamples * 5; % Set maximum attempts to prevent infinite loop
    
    fprintf('Target: Generate %d successful samples\n', NSamples);
    
    while success_count < NSamples && total_attempts < max_attempts
        total_attempts = total_attempts + 1;
        
        % Generate new load factors
        LoadFactorPd  = (rand(NL, 1)*(MaxChangeLoad-MinChangeLoad) + MinChangeLoad);
        LoadFactorQd  = (rand(NL, 1)*(MaxChangeLoad-MinChangeLoad) + MinChangeLoad);
        
        % Set loads
        my_ppc.bus(LoadBuses, PD) = BaseLoadP(LoadBuses) .* LoadFactorPd;
        my_ppc.bus(LoadBuses, QD) = BaseLoadQ(LoadBuses) .* LoadFactorQd;
        
        % Store demand data (store first regardless of success)
        current_demand = my_ppc.bus(:, PD) + 1j * my_ppc.bus(:, QD);
        
        % Solve ACOPF
        my_result = opf(my_ppc, mpopt);
        solve_time = my_result.et;
        
        if(my_result.success == 1)
            success_count = success_count + 1;
            fprintf('Successful sample %d/%d (total attempts %d), solve time: %.4f s, objective: %.4f\n', ...
                    success_count, NSamples, total_attempts, solve_time, my_result.f);
            
            % Store successful sample data
            Dem(:, success_count) = current_demand;
            Gen(:, success_count) = my_result.gen(ACTIVE_GEN_IDX_LIST, PG) + 1j * my_result.gen(ACTIVE_GEN_IDX_LIST, QG);
            
            % VM: bus voltage magnitude
            % VA: bus voltage angle
            vm = my_result.bus(:, VM);
            va = deg2rad(my_result.bus(:, VA));
            Vol(:, success_count) = vm .* exp(va * 1j);
            
            % Record solve time and objective value
            Time(success_count) = solve_time;
            Obj(success_count) = my_result.f;
            
        else
            if mod(total_attempts, 10) == 0  % Report progress every 10 attempts
                fprintf('Attempt %d: Failed (successful: %d/%d), solve time: %.4f s\n', ...
                        total_attempts, success_count, NSamples, solve_time);
            end
        end
    end
    
    % Check if enough samples were successfully generated
    if success_count < NSamples
        warning('Warning: Only generated %d/%d successful samples, reached maximum attempts %d', ...
                success_count, NSamples, max_attempts);
        % Adjust array sizes to match actual successful sample count
        Dem = Dem(:, 1:success_count);
        Gen = Gen(:, 1:success_count);
        Vol = Vol(:, 1:success_count);
        Time = Time(1:success_count);
        Obj = Obj(1:success_count);
        actual_samples = success_count;
    else
        fprintf('\nSuccess! Generated %d successful samples with %d total attempts\n', NSamples, total_attempts);
        actual_samples = NSamples;
    end
    
    % Calculate statistics
    success_rate = success_count / total_attempts * 100;
    fprintf('Success rate: %.2f%% (%d/%d)\n', success_rate, success_count, total_attempts);
    fprintf('Average solve time: %.4f s\n', mean(Time));
    fprintf('Average objective value: %.4f\n', mean(Obj));
    
    % Save Data
    file_name = sprintf('acopf%d(N%d)_gaurantee_dataset_for_train.mat', nb, actual_samples);
    fprintf('Saving data to file: %s\n', file_name);
    save(file_name,'baseMVA','bus', 'branch','gen','gencost',...
        'Dem', 'Gen', 'Vol', 'Ybus', 'EPS_INTERIOR','CorrCoeff','MaxChangeLoad',...
        'Time', 'Obj', 'success_count', 'total_attempts', 'success_rate');  % Add statistical information
    
    fprintf('\nWork completed! Successfully generated %d samples\n', actual_samples);
end