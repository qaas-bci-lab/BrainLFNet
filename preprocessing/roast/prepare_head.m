% SPDX-License-Identifier: GPL-3.0-or-later
% BrainLFNet contributors. Adapted from the ROAST v4.0 preprocessing
% sequence by Yu Huang and the Parra Lab. See THIRD_PARTY_NOTICES.md.
function prepare_head()
root = getenv('BRAINLFNET_ROAST');
out = getenv('BRAINLFNET_STAGE');
addpath(root);
addpath(genpath(fullfile(root, 'lib')));
set(0, 'DefaultFigureVisible', 'off');
subject = fullfile(out, 'head.nii');
ras = convertToRAS(subject);
pad = zeroPadding(ras, 10);
t2 = [];
if isfile(fullfile(out, 't2.nii'))
    t2 = realignT2(fullfile(out, 't2.nii'), pad);
end
start_seg(pad, t2);
tag = fullfile(out, 'seg');
renameSPMres(pad, [tag '.nii']);
segTouchup([tag '.nii'], [tag '_SPM.nii']);
seg = load_untouch_nii([tag '_SPM_masks.nii']);
a = load([tag '_seg8.mat'], 'image', 'tpm', 'Affine');
% ROAST's four template landmarks use one-based voxel indices.
key = [61 139 98; 61 9 100; 11 62 93; 111 63 93];
tr = inv(a.image(1).mat) * inv(a.Affine) * a.tpm(1).mat;
lm = round([key ones(4,1)] * tr');
cfg = jsondecode(fileread(getenv('BRAINLFNET_CONFIG')));
names = cfg.electrodes;
para = struct('capType','1010','elecType','disc','elecSize',[8 3],'elecOri',[]);
[para, order] = elecPreproc(subject, names, para);
active = names(order);
assert(isequal(active(:), names(:)), 'Electrode order differs from model_config.json');
opt = struct('elecPara',para,'zeroPad',10,'resamp',0,'isNonRAS',0);
electrodePlacement(subject, seg, a.image, lm(:,1:3), active, opt, 'lf');
end
