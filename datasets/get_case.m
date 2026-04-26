function caseData = get_case(caseName)
    % Load the relevant MATPOWER case
    switch caseName
        case {'case57', 57}
            caseData = loadcase('case57');
            return;
        case {'case89', 89}
            caseData = loadcase('case89pegase');
            return;
        case {'case118', 118}
            caseData = loadcase('case118');
            return;
        case {'case189', 189}
            caseData = loadcase('nesta_case189_edin');
            return;
        case {'case500', 500}
            caseData = loadcase('case_ACTIVSg500');
            return;
        otherwise
            error('Unknown case'); 
    end
end
