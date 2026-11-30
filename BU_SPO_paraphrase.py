# coding: utf-8
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

# convert tensor to numpy
import tensorflow as tf
# os.environ['DISABLE_COLAB_TF_IMPORT_HOOK'] = '1'
# tf.compat.v1.enable_eager_execution()
# tf.enable_eager_execution()

import sys
import attr
from config import config
import nltk
import spacy
from functools import partial
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
# nltk.download('wordnet')
from nltk.corpus import wordnet as wn
from get_NE_list import NE_list
import numpy as np
# import tensorflow as tf
from unbuffered import Unbuffered
# for Universal Sentence Encoder
import tensorflow_hub as hub
USE_module_url = "https://tfhub.dev/google/universal-sentence-encoder/4"
USE_model = hub.load(USE_module_url)
# for Sentence Bert socre
# from sentence_transformers import SentenceTransformer, util
# embedder = SentenceTransformer('distilbert-base-nli-stsb-mean-tokens')


sys.stdout = Unbuffered(sys.stdout)
# from pywsd.lesk import simple_lesk as disambiguate

nlp = spacy.load('en_core_web_sm')
# Penn TreeBank POS tags:
# http://www.ling.upenn.edu/courses/Fall_2003/ling001/penn_treebank_pos.html

supported_pos_tags = [
    'CC',  # coordinating conjunction, like "and but neither versus whether yet so"
    # 'CD',   # Cardinal number, like "mid-1890 34 forty-two million dozen"
    # 'DT',   # Determiner, like all "an both those"
    # 'EX',   # Existential there, like "there"
    # 'FW',   # Foreign word
    # 'IN',   # Preposition or subordinating conjunction, like "among below into"
    'JJ',  # Adjective, like "second ill-mannered"
    'JJR',  # Adjective, comparative, like "colder"
    'JJS',  # Adjective, superlative, like "cheapest"
    # 'LS',   # List item marker, like "A B C D"
    # 'MD',   # Modal, like "can must shouldn't"
    'NN',  # Noun, singular or mass
    'NNS',  # Noun, plural
    'NNP',  # Proper noun, singular
    'NNPS',  # Proper noun, plural
    # 'PDT',  # Predeterminer, like "all both many"
    # 'POS',  # Possessive ending, like "'s"
    # 'PRP',  # Personal pronoun, like "hers herself ours they theirs"
    # 'PRP$',  # Possessive pronoun, like "hers his mine ours"
    'RB',  # Adverb
    'RBR',  # Adverb, comparative, like "lower heavier"
    'RBS',  # Adverb, superlative, like "best biggest"
    # 'RP',   # Particle, like "board about across around"
    # 'SYM',  # Symbol
    # 'TO',   # to
    # 'UH',   # Interjection, like "wow goody"
    'VB',  # Verb, base form
    'VBD',  # Verb, past tense
    'VBG',  # Verb, gerund or present participle
    'VBN',  # Verb, past participle
    'VBP',  # Verb, non-3rd person singular present
    'VBZ',  # Verb, 3rd person singular present
    # 'WDT',  # Wh-determiner, like "that what whatever which whichever"
    # 'WP',   # Wh-pronoun, like "that who"
    # 'WP$',  # Possessive wh-pronoun, like "whose"
    # 'WRB',  # Wh-adverb, like "however wherever whenever"
]


@attr.s
class SubstitutionCandidate:
    token_position = attr.ib()
    similarity_rank = attr.ib()
    original_token = attr.ib()
    candidate_word = attr.ib()


def vsm_similarity(doc, original, synonym):
    window_size = 3
    start = max(0, original.i - window_size)
    return doc[start: original.i + window_size].similarity(synonym)


def USE_similarity(input, adv_text):
    input_embed = USE_model([input]).numpy()
    adv_embed = USE_model([adv_text]).numpy()
    USE_score = np.inner(input_embed, adv_embed)
    return USE_score[0][0]

'''
def sentence_bert(input, adv_text):
    # print("Xinghao check original input:", input)
    refs_embedding = embedder.encode([input], convert_to_tensor=True)
    cands_embedding = embedder.encode([adv_text], convert_to_tensor=True)
    sentence_bert_score = util.pytorch_cos_sim(cands_embedding, refs_embedding)[0]

    return sentence_bert_score
'''
def _get_wordnet_pos(spacy_token):
    '''Wordnet POS tag'''
    pos = spacy_token.tag_[0].lower()
    if pos in ['r', 'n', 'v']:  # adv, noun, verb
        return pos
    elif pos == 'j':
        return 'a'  # adj


def _synonym_prefilter_fn(token, synonym):
    '''
    Similarity heuristics go here
    '''
    if (len(synonym.text.split()) > 2 or (  # the synonym produced is a phrase
            synonym.lemma == token.lemma) or (  # token and synonym are the same
            synonym.tag != token.tag) or (  # the pos of the token synonyms are different
            token.text.lower() == 'be')):  # token is be
        return False
    else:
        return True


def _generate_synonym_candidates(token, token_position, rank_fn=None):
    '''
    Generate synonym candidates.
    For each token in the doc, the list of WordNet synonyms is expanded.
    :return candidates, a list, whose type of element is <class '__main__.SubstitutionCandidate'>
            like SubstitutionCandidate(token_position=0, similarity_rank=10, original_token=Soft, candidate_word='subdued')
    '''
    if rank_fn is None:
        rank_fn = vsm_similarity
    candidates = []
    if token.tag_ in supported_pos_tags:
        wordnet_pos = _get_wordnet_pos(token)  # 'r', 'a', 'n', 'v' or None
        wordnet_synonyms = []

        synsets = wn.synsets(token.text, pos=wordnet_pos)
        for synset in synsets:
            wordnet_synonyms.extend(synset.lemmas())

        synonyms = []
        for wordnet_synonym in wordnet_synonyms:
            spacy_synonym = nlp(wordnet_synonym.name().replace('_', ' '))[0]
            synonyms.append(spacy_synonym)

        synonyms = filter(partial(_synonym_prefilter_fn, token), synonyms)

        candidate_set = set()
        for _, synonym in enumerate(synonyms):
            candidate_word = synonym.text
            if candidate_word in candidate_set:  # avoid repetition
                continue
            candidate_set.add(candidate_word)
            candidate = SubstitutionCandidate(
                token_position=token_position,
                similarity_rank=None,
                original_token=token,
                candidate_word=candidate_word)
            candidates.append(candidate)
    return candidates

from itertools import product, islice

def _get_single_token_replacements(token, NE_tags, NE_candidates, use_NE=True):
    '''Helper to get list of replacement strings for one token (NE or WordNet).'''
    if use_NE and token.ent_type_ in NE_tags:
        return [NE_candidates[token.ent_type_]]
    cands = _generate_synonym_candidates(token=token, token_position=token.i)
    return [c.candidate_word for c in cands]


def _generate_ngram_candidates(doc, positions, NE_tags, NE_candidates, use_NE=True, max_candidates=50):
    '''
    Generate n-gram candidates for a tuple of adjacent positions (pos_1, ..., pos_n).
    '''
    rep_lists = []
    for pos in positions:
        reps = _get_single_token_replacements(doc[pos], NE_tags, NE_candidates, use_NE)
        if not reps:
            return []  # require every token in the n-gram to have a valid replacement
        rep_lists.append(reps)

    span = doc[positions[0]:positions[-1] + 1]
    candidates = []
    for word_tuple in islice(product(*rep_lists), max_candidates):
        candidates.append(
            SubstitutionCandidate(
                token_position=positions,
                similarity_rank=None,
                original_token=span,
                candidate_word=' '.join(word_tuple)
            )
        )
    return candidates


def _compile_perturbed_tokens(doc, accepted_candidates):
    '''
    Traverse the list of accepted candidates and do the token substitutions.
    '''
    word_by_position = {}
    for candidate in accepted_candidates:
        pos = candidate.token_position
        if isinstance(pos, tuple):
            words = candidate.candidate_word.replace('_', ' ').split(' ')
            for p, w in zip(pos, words):
                word_by_position[p] = w
        else:
            word_by_position[pos] = candidate.candidate_word.replace('_', ' ')

    return [word_by_position.get(position, token.text) for position, token in enumerate(doc)]


def PWWS(
        doc,
        true_y,
        dataset,
        word_saliency_list=None,
        rank_fn=None,
        heuristic_fn=None,
        halt_condition_fn=None,
        verbose=True,
        n=2):  # <--- set n=1 (unigram), n=2 (bigram), n=3 (trigram), etc.

    # defined in Eq.(8)
    def softmax(x):
        exp_x = np.exp(x)
        softmax_x = exp_x / np.sum(exp_x)
        return softmax_x

    heuristic_fn = heuristic_fn or (lambda _, candidate: candidate.similarity_rank)
    halt_condition_fn = halt_condition_fn or (lambda perturbed_text: False)
    perturbed_doc = doc
    perturbed_text = perturbed_doc.text

    substitute_count = 0  # calculate how many substitutions used in a doc
    substitute_tuple_list = []  # save the information of substitute word

    word_saliency_array = np.array([word_tuple[2] for word_tuple in word_saliency_list])
    word_saliency_array = softmax(word_saliency_array)

    NE_candidates = NE_list.L[dataset][true_y]

    NE_tags = list(NE_candidates.keys())
    use_NE = True  # whether use NE as a substitute

    max_len = config.word_max_len[dataset]
    USE_score = np.nan

    for idx in range(len(word_saliency_list) - n + 1):
        window = word_saliency_list[idx:idx + n]
        positions = tuple(item[0] for item in window)

        # Ensure tokens are contiguous in the doc and within max_len
        if positions[-1] >= max_len or positions[-1] - positions[0] != n - 1:
            continue

        candidates = _generate_ngram_candidates(
            doc, positions, NE_tags, NE_candidates, use_NE=use_NE, max_candidates=50
        )
        if len(candidates) == 0:
            continue

        sorted_candidates = zip(map(partial(heuristic_fn, doc.text), candidates), candidates)
        sorted_candidates = list(sorted(sorted_candidates, key=lambda t: t[0]))
        delta_p_star, substitute = sorted_candidates.pop()

        ngram_saliency = sum(word_saliency_array[p] for p in positions)
        ngram_text = ' '.join(item[1].text for item in window)
        ngram_tag = '_'.join(item[1].tag_ for item in window)

        substitute_tuple_list.append(
            (positions, ngram_text, substitute, delta_p_star * ngram_saliency, ngram_tag)
        )

    sorted_substitute_tuple_list = sorted(substitute_tuple_list, key=lambda t: t[3], reverse=True)

    NE_count = 0
    change_tuple_list = []
    used_positions = set()

    for (positions, token_str, substitute, score, tag) in sorted_substitute_tuple_list:
        if any(p in used_positions for p in positions):
            continue
        used_positions.update(positions)

        orig_tokens = nlp(token_str)
        if any(t.ent_type_ in NE_tags for t in orig_tokens):
            NE_count += 1

        change_tuple_list.append((positions, token_str, substitute, score, tag))
        perturbed_text = ' '.join(_compile_perturbed_tokens(perturbed_doc, [substitute]))
        perturbed_doc = nlp(perturbed_text)
        substitute_count += 1

        if halt_condition_fn(perturbed_text):
            original_text = ' '.join([token.text for token in doc])
            USE_score = USE_similarity(original_text, perturbed_text)
    if verbose:
        print("use", substitute_count, "substitution; use", NE_count, 'NE')
    sub_rate = substitute_count / len(doc)
    if substitute_count == 0:
        NE_rate = 0
    else:
        NE_rate = NE_count / substitute_count
    return USE_score, perturbed_text, substitute_count, sub_rate, NE_rate, change_tuple_list