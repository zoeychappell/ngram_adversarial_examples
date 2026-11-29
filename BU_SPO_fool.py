
# coding: utf-8
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import sys
import argparse
import os
import csv
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from hownet_candidates.read_files import split_imdb_files
from word_level_process import word_process, get_tokenizer
from char_level_process import char_process
from neural_networks import word_cnn, char_cnn, bd_lstm, lstm
from BU_SPO_adversarial_tools import ForwardGradWrapper, adversarial_paraphrase
import tensorflow as tf
from keras import backend as K
import time
from unbuffered import Unbuffered

# HowNet
import pickle

# Add to import our model
import keras

# Added because dataset_5000.pkl needs to see data_utils_utf8.py and glove_utils.py
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'hownet_candidates'
    )
)

with open('aux_files/dataset_50000.pkl', 'rb') as f:
    dataset_dict = pickle.load(f)

# Changed this file
with open('word_candidates_sense_0515.pkl', 'rb') as fp:
    word_candidate = pickle.load(fp)

sys.stdout = Unbuffered(sys.stdout)

# Commented out below
# config = tf.ConfigProto(allow_soft_placement=True)
# config.gpu_options.allow_growth = True
# K.set_session(tf.Session(config=config))
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"


parser = argparse.ArgumentParser(
    description='Craft adversarial examples for a text classifier.'
)

parser.add_argument(
    '--clean_samples_cap',
    help='Amount of clean(test) samples to fool',
    type=int,
    default=50
)

parser.add_argument(
    '-m', '--model',
    help='The model of text classifier',
    choices=['word_cnn', 'char_cnn', 'word_lstm', 'word_bdlstm'],
    default='word_bdlstm'
)

parser.add_argument(
    '-d', '--dataset',
    help='Data set',
    # Changed choices and default to IMDB instead of AG News
    choices=['imdb'],
    default='imdb'
)

parser.add_argument(
    '-l', '--level',
    help='The level of process dataset',
    choices=['word', 'char'],
    default='word'
)

# ============================================================
# CHANGE 1: JONAH HERE! 
# I added an argument to select which version we want to run. 
# ============================================================

parser.add_argument(
    '--method',
    choices=['bigram_only', 'trigram_only', 'combined'],
    required=True,
    help='Attack candidate generation strategy.'
)


def write_origin_input_texts(
    origin_input_texts_path,
    test_texts,
    test_samples_cap=None
):
    if test_samples_cap is None:
        test_samples_cap = len(test_texts)

    os.makedirs(os.path.dirname(origin_input_texts_path), exist_ok=True)

    with open(origin_input_texts_path, 'a', encoding='utf-8') as f:
        for i in range(test_samples_cap):
            f.write(test_texts[i] + '\n')


def safe_mean(values):
    """Calculate a mean without dividing by zero."""
    if len(values) == 0:
        return np.nan

    return float(np.nanmean(values))


def fool_text_classifier():

    clean_samples_cap = args.clean_samples_cap

    print('clean_samples_cap:', clean_samples_cap)
    print('Experiment method:', args.method)

    # Get tokenizer
    dataset = args.dataset
    tokenizer = get_tokenizer(dataset)

    # Read data set
    x_test = y_test = None
    test_texts = None

    if dataset == 'imdb':

        train_texts, train_labels, test_texts, test_labels = split_imdb_files()

        if args.level == 'word':
            x_train, y_train, x_test, y_test = word_process(
                train_texts,
                train_labels,
                test_texts,
                test_labels,
                dataset
            )

        elif args.level == 'char':
            x_train, y_train, x_test, y_test = char_process(
                train_texts,
                train_labels,
                test_texts,
                test_labels,
                dataset
            )

    # Write clean examples into a txt file
    clean_texts_path = r'./fool_result/{}/clean_{}.txt'.format(
        dataset,
        str(clean_samples_cap)
    )

    if not os.path.isfile(clean_texts_path):
        write_origin_input_texts(clean_texts_path, test_texts)

    # Select the model and load the trained weights
    assert args.model[:4] == args.level

    model = None

    if args.model == "word_cnn":
        model = word_cnn(dataset)

    elif args.model == "word_bdlstm":
        model = keras.models.load_model('bilstm_imdb.keras')

    elif args.model == "char_cnn":
        model = char_cnn(dataset)

    elif args.model == "word_lstm":
        model = lstm(dataset)

    model_path = r'./runs/{}/{}.dat'.format(dataset, args.model)

    if args.model != "word_bdlstm":
        model.load_weights(model_path)

    print('model path:', model_path)

    # Evaluate classification accuracy of model on clean samples
    scores_origin = model.evaluate(
        x_test[:clean_samples_cap],
        y_test[:clean_samples_cap]
    )

    print(
        'clean samples origin test_loss: %f, accuracy: %f'
        % (scores_origin[0], scores_origin[1])
    )

    all_scores_origin = model.evaluate(x_test, y_test)

    print(
        'all origin test_loss: %f, accuracy: %f'
        % (all_scores_origin[0], all_scores_origin[1])
    )

    grad_guide = ForwardGradWrapper(model)

    classes_prediction = grad_guide.predict_classes(
        x_test[:clean_samples_cap]
    )

    print('Crafting adversarial examples...')

    total_perturbated_text = 0
    successful_perturbations = 0
    failed_perturbations = 0

    sub_word_list = []
    sub_rate_list = []
    NE_rate_list = []
    bigram_rate_list = []
    USE_score_list = []

    # ============================================================
    # CHANGE 2: Added separate metric lists for successful attacks.
    # These will be used for the primary AWR and USE summaries.
    # ============================================================

    successful_sub_word_list = []
    successful_sub_rate_list = []
    successful_USE_score_list = []

    start_cpu = time.perf_counter()

    adv_text_path = r'./fool_result/{}/{}/adv_{}.txt'.format(
        dataset,
        args.model,
        str(clean_samples_cap)
    )

    change_tuple_path = r'./fool_result/{}/{}/change_tuple_{}.txt'.format(
        dataset,
        args.model,
        str(clean_samples_cap)
    )

    # Make the OS path
    os.makedirs(os.path.dirname(adv_text_path), exist_ok=True)

    file_1 = open(adv_text_path, "a", encoding='utf-8')
    file_2 = open(change_tuple_path, "a", encoding='utf-8')

    # ============================================================
    # CHANGE 3: Create CSV output files.
    #
    # metrics_per_example.csv:
    # One row per test example and experiment method.
    #
    # metrics_summary.csv:
    # One row per experimental run containing aggregate metrics.
    #
    # run_id distinguishes separate executions.
    # ============================================================

    output_directory = os.path.dirname(adv_text_path)

    metrics_path = os.path.join(
        output_directory,
        'metrics_per_example.csv'
    )

    summary_path = os.path.join(
        output_directory,
        'metrics_summary.csv'
    )

    # Unique identifier for this execution
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

    metrics_exists = (
        os.path.isfile(metrics_path)
        and os.path.getsize(metrics_path) > 0
    )

    summary_exists = (
        os.path.isfile(summary_path)
        and os.path.getsize(summary_path) > 0
    )

    metrics_file = open(
        metrics_path,
        'a',
        newline='',
        encoding='utf-8'
    )

    summary_file = open(
        summary_path,
        'a',
        newline='',
        encoding='utf-8'
    )

    metrics_writer = csv.DictWriter(
        metrics_file,
        fieldnames=[
            'run_id',
            'sample_index',
            'method',
            'eligible',
            'success',
            'AWR_words',
            'AWR_rate',
            'USE'
        ]
    )

    summary_writer = csv.DictWriter(
        summary_file,
        fieldnames=[
            'run_id',
            'method',
            'dataset',
            'model',
            'requested_samples',
            'eligible_samples',
            'successful_attacks',
            'failed_attacks',
            'ASR',
            'AWR_words',
            'AWR_rate',
            'USE',
            'AWR_words_all',
            'AWR_rate_all',
            'USE_all'
        ]
    )

    if not metrics_exists:
        metrics_writer.writeheader()

    if not summary_exists:
        summary_writer.writeheader()

    # ============================================================
    # CHANGE 4: Record every sample, including samples that were
    # not initially classified correctly.
    #
    # This allows the three approaches to be compared using the
    # same original sample indices.
    # ============================================================

    for index, text in enumerate(test_texts[:clean_samples_cap]):

        sub_rate = 0
        NE_rate = 0

        # Initially correctly classified example
        if np.argmax(y_test[index]) == classes_prediction[index]:

            total_perturbated_text += 1

            # If the ground truth label matches the prediction
            USE_score, adv_doc, adv_y, sub_word, sub_rate, NE_rate, bigram_rate, change_tuple_list = adversarial_paraphrase(
                input_text=text,
                true_y=np.argmax(y_test[index]),
                grad_guide=grad_guide,
                tokenizer=tokenizer,
                dataset=dataset,
                dataset_dict=dataset_dict,
                word_candidate=word_candidate,
                level=args.level
            )

            # Determine attack success
            success = adv_y != np.argmax(y_test[index])
            if success == 1:

                successful_perturbations += 1

                print(
                    '{}. Successful example crafted.'.format(index)
                )
            
                # CHANGE 5: Track metrics for successful attacks
                successful_sub_word_list.append(sub_word)
                successful_sub_rate_list.append(sub_rate)
                successful_USE_score_list.append(USE_score)

            else:

                failed_perturbations += 1

                print('{}. Failure.'.format(index))
            # NOTE: Zoey added for debugging help
            #print("DEBUG adv_y:", adv_y)
            #print("DEBUG adv_y type:", type(adv_y))
            #print("DEBUG adv_y shape:", np.asarray(adv_y).shape)
            #print("DEBUG true label:", np.argmax(y_test[index]))
            text = adv_doc

            # Existing metric lists
            sub_word_list.append(sub_word)
            sub_rate_list.append(sub_rate)
            NE_rate_list.append(NE_rate)
            bigram_rate_list.append(bigram_rate)
            USE_score_list.append(USE_score)

            file_2.write(
                str(index) + str(change_tuple_list) + '\n'
            )

            # ====================================================
            # CHANGE 6: Write per-example metrics to CSV.
            # ====================================================

            metrics_writer.writerow({
                'run_id': run_id,
                'sample_index': index,
                'method': args.method,
                'eligible': 1,
                'success': success,
                'AWR_words': sub_word,
                'AWR_rate': sub_rate,
                'USE': USE_score
            })

        else:

            # ====================================================
            # CHANGE 7: Record ineligible examples.
            #
            # They are not included in the ASR denominator.
            # Empty metric fields indicate no attack was attempted.
            # ====================================================

            metrics_writer.writerow({
                'run_id': run_id,
                'sample_index': index,
                'method': args.method,
                'eligible': 0,
                'success': '',
                'AWR_words': '',
                'AWR_rate': '',
                'USE': ''
            })

        # Existing adversarial text output
        file_1.write(text + "\n")

    end_cpu = time.perf_counter()

    print('CPU second:', end_cpu - start_cpu)

    # ============================================================
    # CHANGE 8: Calculate metrics safely.
    #
    # ASR = successful attacks / eligible samples
    #
    # Primary AWR and USE averages are calculated over successful
    # attacks only.
    #
    # Additional averages across all attempted attacks are retained
    # as supplementary measurements.
    # ============================================================

    ASR = (
        successful_perturbations / total_perturbated_text
        if total_perturbated_text > 0
        else np.nan
    )

    # Successful attacks only
    AWR_words = safe_mean(successful_sub_word_list)
    AWR_rate = safe_mean(successful_sub_rate_list)
    USE_mean = safe_mean(successful_USE_score_list)

    # All attempted attacks
    AWR_words_all = safe_mean(sub_word_list)
    AWR_rate_all = safe_mean(sub_rate_list)
    USE_mean_all = safe_mean(USE_score_list)

    # Existing supplementary metrics
    mean_NE_rate = safe_mean(NE_rate_list)
    mean_bigram_rate = safe_mean(bigram_rate_list)

    # ============================================================
    # CHANGE 9: Print the final experimental results.
    # ============================================================

    print('\n========== EXPERIMENT RESULTS ==========')

    print('Run ID:', run_id)
    print('Method:', args.method)

    print('Requested samples:', clean_samples_cap)
    print('Eligible samples:', total_perturbated_text)

    print('Successful attacks:', successful_perturbations)
    print('Failed attacks:', failed_perturbations)

    print('ASR:', ASR)

    print('AWR (successful attacks, words):', AWR_words)
    print('AWR (successful attacks, rate):', AWR_rate)

    print('USE (successful attacks):', USE_mean)

    print('AWR (all attempts, words):', AWR_words_all)
    print('AWR (all attempts, rate):', AWR_rate_all)

    print('USE (all attempts):', USE_mean_all)

    print('Mean NE rate:', mean_NE_rate)
    print('Mean bigram rate:', mean_bigram_rate)

    # ============================================================
    # CHANGE 10: Save one summary row for this experiment.
    # ============================================================

    summary_writer.writerow({
        'run_id': run_id,
        'method': args.method,
        'dataset': dataset,
        'model': args.model,
        'requested_samples': clean_samples_cap,
        'eligible_samples': total_perturbated_text,
        'successful_attacks': successful_perturbations,
        'failed_attacks': failed_perturbations,
        'ASR': ASR,
        'AWR_words': AWR_words,
        'AWR_rate': AWR_rate,
        'USE': USE_mean,
        'AWR_words_all': AWR_words_all,
        'AWR_rate_all': AWR_rate_all,
        'USE_all': USE_mean_all
    })

    print('\nCSV files saved:')
    print(metrics_path)
    print(summary_path)

    # Close files
    metrics_file.close()
    summary_file.close()

    file_1.close()
    file_2.close()


if __name__ == '__main__':

    args = parser.parse_args()

    fool_text_classifier()
