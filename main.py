"""main.py

Usage:
    main.py [options] [--help] <command> [<args>...]
    main.py (-h | --help)

Options:
    -h --help       Show this screen

Commands:
    tumorseg    tumor/stroma segmentation using DeepLab v3+
    segment     nuclear segmentation and classification using HoVer-Net
    feature     feature extraction (morphological, texture, topological)
    aggregate   aggregate per-cell features into slide-level features
    score       compute TIGERS risk score from slide-level features
    visual      visualization of segmentation and cell graph

Use 'main.py <command> --help' to show their options and usage.
"""
tumorseg_cli = """
Arguments for tumor/stroma segmentation using DeepLab v3+.

Usage:
    tumorseg --wsi_path=<filepath> --output_dir=<path>
             [--tumor_model=<path>] [--stroma_model=<path>]
             [--feature_dir=<path>]
             [--tumor_only] [--stroma_only]

Option:
    --wsi_path=<filepath>      Path to input WSI (.ndpi / .svs / .mrxs / etc.).
    --output_dir=<path>        Directory to save masks and intermediate files.
    --tumor_model=<path>       Path to tumor model weights.
                               [default: deeplabv3-plus-pytorch-main/logtumor1129/best_epoch_weights.pth]
    --stroma_model=<path>      Path to stroma model weights.
                               [default: deeplabv3-plus-pytorch-main/logstroma1122/best_epoch_weights.pth]
    --feature_dir=<path>       If given, compute and save architecture features
                               (Tumor_Bed_Angle_Mean_Std) to this directory,
                               ready for F5_AggregateFeatures to pick up.
    --tumor_only               Run tumor segmentation only.
    --stroma_only              Run stroma segmentation only.
"""

segment_cli = """
Arguments for nuclear segmentation and classification using HoVer-Net.

Usage:
    segment --input_dir=<path> --output_dir=<path>

Option:
    --input_dir=<path>     Path to input data directory. Assumes the files are not nested within directory.
    --output_dir=<path>    Path to output directory.
"""

feature_cli = """
Arguments for feature extract.

Usage:
    feature --json_path=<filepath> --wsi_path=<filepath> --output_path=<folderpath> [--xml_path=<path>]

Option:
    --json_path=<filepath>     Path to HoVer-Net output, it show be a json file.
    --wsi_path=<filepath>      Path to wsi file.
    --output_path=<folderpath>   Path to output.
    --xml_path=<path>      Path to xml. The xml is an annotation file of ImageScope. Only extract the feature in the annotation.[default: None]
"""

aggregate_cli = """
Arguments for slide-level feature aggregation.

Usage:
    aggregate --feature_dir=<path> --output_csv=<filepath> [--sample_name=<name>]

Option:
    --feature_dir=<path>       Directory containing per-sample F3 output folders.
    --output_csv=<filepath>    Path to write the slide-level feature table.
    --sample_name=<name>       Aggregate only this sample. [default: None]
"""

score_cli = """
Arguments for TIGERS risk score computation.

Usage:
    score --features_csv=<filepath> --output_csv=<filepath> [--model_json=<path>]

Option:
    --features_csv=<filepath>  Slide-level feature table from aggregate step.
    --output_csv=<filepath>    Path to write TIGERS scores.
    --model_json=<path>        Path to locked_coefficients.json.
                               [default: tigers_model/locked_coefficients.json]
"""

visual_cli = """
Arguments for visual.

Usage:
    visual --feature_path=<filepath> --wsi_path=<filepath> --xml_path=<filepath>

Option:
    --feature_path=<filepath>  Path to feature folder, it show be a folder including feature and edge .csv file.
    --wsi_path=<filepath>      Path to wsi file. 
    --xml_path=<filepath>      Path to xml file. The xml is an annotation file of ImageScope.\
                               Only plot in the scale of annotation.[default: None]
"""

from docopt import docopt

if __name__ == '__main__':
    sub_cli_dict = {'tumorseg':  tumorseg_cli,
                    'segment':   segment_cli,
                    'feature':   feature_cli,
                    'aggregate': aggregate_cli,
                    'score':     score_cli,
                    'visual':    visual_cli}
    args = docopt(__doc__, help=False, options_first=True)
    sub_cmd = args.pop('<command>')
    sub_cmd_args = args.pop('<args>')

    if args['--help'] and sub_cmd is not None:
        if sub_cmd in sub_cli_dict: 
            print(sub_cli_dict[sub_cmd])
        else:
            print(__doc__)
        exit()
    if args['--help'] or sub_cmd is None:
        print(__doc__)
        exit()
    
    sub_args = docopt(sub_cli_dict[sub_cmd], argv=sub_cmd_args, help=True)
    sub_args = {k.replace('--', '') : v for k, v in sub_args.items()}
    print(sub_args)
    if sub_cmd == 'tumorseg':
        from F2_TumorSegment import segment_wsi
        tumor_model  = sub_args.get('tumor_model') or \
                       'deeplabv3-plus-pytorch-main/logtumor1129/best_epoch_weights.pth'
        stroma_model = sub_args.get('stroma_model') or \
                       'deeplabv3-plus-pytorch-main/logstroma1122/best_epoch_weights.pth'
        segment_wsi(
            wsi_path         = sub_args['wsi_path'],
            output_dir       = sub_args['output_dir'],
            tumor_model_path = tumor_model,
            stroma_model_path= stroma_model,
            run_tumor        = not sub_args.get('stroma_only', False),
            run_stroma       = not sub_args.get('tumor_only',  False),
            feature_dir      = sub_args.get('feature_dir'),
        )
    elif sub_cmd=='segment':
        from F1_CellSegment import fun1
        import sys
        sys.path.append('Hover')
        fun1(**sub_args)
    elif sub_cmd=='feature':
        from F3_FeatureExtract import fun3
        if sub_args['xml_path'] == 'None':
            sub_args['xml_path'] = None
        fun3(**sub_args)
    elif sub_cmd=='aggregate':
        from F5_AggregateFeatures import fun5
        sample_name = sub_args.get('sample_name')
        if sample_name == 'None':
            sample_name = None
        fun5(sub_args['feature_dir'], sub_args['output_csv'],
             sample_name=sample_name)
    elif sub_cmd=='score':
        from F6_TIGERSScore import fun6
        model_json = sub_args.get('model_json') or \
                     'tigers_model/locked_coefficients.json'
        fun6(sub_args['features_csv'], sub_args['output_csv'],
             model_json_path=model_json)
    elif sub_cmd=='visual':
        from F4_Visualization import fun4
        fun4(**sub_args)