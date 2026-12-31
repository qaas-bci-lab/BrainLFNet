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
extras = jsondecode(getenv('BRAINLFNET_EXTRAS'));
if ~isempty(extras)
    placeExtras(subject, seg, a.image, lm(:,1:3), extras, out);
end
end

function placeExtras(subject, seg, image, landmarks, names, out)
% Fit all additional candidates together. Rasterize separately so neighboring
% alternatives never overwrite each other or the original 10-10 array.
para = struct('capType','1005','elecType','disc','elecSize',[8 3],'elecOri',[]);
[para, order] = elecPreproc(subject, names, para);
names = names(order);
scalp = seg.img > 0;
surface = mask2EdgePointCloud(scalp, 'erode', ones(3,3,3));
cap = table2cell(readtable('capInfo.xlsx','Sheet','10-05'));
[points, center] = fitCap2individual(scalp, surface, landmarks, image, cap, para.indP, 0, 0);
[clean, filled] = cleanScalp(scalp, surface);
smooth = mask2EdgePointCloud(clean, 'erode', ones(3,3,3));
[~, neighbors] = project2ClosestSurfacePoints(points, smooth, center);
resolution = mean(diag(image(1).mat(1:3,1:3)));
clouds = placeAndModelElectrodes(points, neighbors(1:100,:)', smooth, filled, ...
                                names, para, resolution, 0, 'extra');
mask = seg;
for j = 1:numel(names)
    mask.img = uint8(generateElecMask(clouds(j), size(scalp), names(j), 1));
    save_untouch_nii(mask, fullfile(out, ['extra_' names{j} '.nii']));
end
end
