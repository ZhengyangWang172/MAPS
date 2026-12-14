import os, json, time, tifffile
from MAPS.MitoTracker.predict.make_predictions import load_model_from_config, make_prediction, shorten_filename

mp  = r'C:\...\AdditionalHBSSTraining\Results' #model path
out = r'%F%\output_0.75' # output path
files = json.load(open(r'%F%\Cell3.json')) #the json file that corresponds with input figure

for r in range(1, 7):
    os.makedirs(os.path.join(out, 'Run_' + str(r)), exist_ok=True)
    m = load_model_from_config(mp, 'Run', r)
    for e in files:
        o = os.path.join(out, 'Run_' + str(r), shorten_filename(e['file_name']))
        if os.path.exists(o):
            continue
        print(time.ctime()[11:19], 'Run', r, e['file_name'])
        pred = make_prediction(
            img_path=os.path.join(e['input_file_path'], e['file_name']),
            model=m,
            model_yaml=os.path.join(mp, 'Run_' + str(r), 'args.yaml'),
            patch_size=[32, 256, 256], stride=[16, 128, 128],
            extract_channel=None,
            threshold_file=None,
            nhs_lower_threshold_quantile=0.0075)
        tifffile.imwrite(o, pred.astype('uint8'), imagej=True,
                         metadata={'axes': 'ZYX'}, compression='zlib')
print('prediction done')