import pefile
import capstone
import sys
import zlib
import itertools
import pymongo
import typing
import re
import random
import time
import dummyMapReduce as mr

from pathlib import Path
from hashlib import sha256
from collections import Counter

# ---------------------------------------------------------
# DATABASE COMMUNICATION FUNCTIONS
# ---------------------------------------------------------
MONGO_HOST = "localhost"
MONGO_PORT = 27017
MONGO_USER = None
MONGO_PASSWORD = None

intervals = [
    (0.9, 1.0),
    (0.8, 0.9),
    (0.7, 0.8),
    (0.6, 0.7),
    (0.5, 0.6)
]

class DBClient:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._client = pymongo.MongoClient(MONGO_HOST, MONGO_PORT, username=MONGO_USER, password=MONGO_PASSWORD)
            
        return cls._instance

    def getDB(self, dbName: str):
        return self._instance._client[dbName]

    def insert(dbName: str, collectionName: str, document: dict):
        db = DBClient().getDB(dbName)
        collection = db[collectionName]
        # check if we have a single document or multiple documents
        if isinstance(document, list):
            collection.insert_many(document)
        else:
            collection.insert_one(document)

    def search(dbName: str, collectionName: str, fieldName: str, fieldValue: typing.Any):
        db = DBClient().getDB(dbName)
        collection = db[collectionName]
        cursor = collection.find({fieldName: fieldValue})
        
        for doc in cursor:
            print(doc)

# ---------------------------------------------------------
# MAP-REDUCE FRAMEWORK & INVERTED INDEX METHOD
# ---------------------------------------------------------
class InvertedIndexMR(mr.MapReduce):
    def __init__(self, db_collection):
        super().__init__()
        self.db_collection = db_collection
        
    def map(self, file_hash, ngrams):
        # Emit each unique n-gram to avoid duplicate mappings per file
        for ngram in set(ngrams):
            self.emit(ngram, file_hash)

    def reduce(self, ngram, file_hashes):
        # Store in the inverted index collection
        self.db_collection.insert_one({
            "ngram": ngram,
            "hashes": list(set(file_hashes))
        })

# Guess what this function does
def build_inverted_index_map_reduce(database):
    print("[*] Building Inverted Index via MapReduce...")
    features_col = database["features"]
    inverted_col = database["inverted"]
    
    inverted_col.drop() # Clear previous runs
    
    # Extract items for MR framework: (hash, ngrams)
    items = [(doc["hash"], doc["ngrams"]) for doc in features_col.find()]
    
    mr = InvertedIndexMR(inverted_col)
    mr.run(items)
    
    # Create index for faster querying
    inverted_col.create_index("ngram")
    print("[+] Inverted Index Built.")

def build_inverted_index_aggregation_pipeline(database):
    print("[*] Building Inverted Index via Aggregation Pipeline...")
    features_col = database["features"]
    inverted_col = database["inverted"]
    
    # The Aggregation Pipeline
    pipeline = [
        # 1. Deconstruct the ngrams array so we have one document per n-gram
        {
            "$unwind": "$ngrams"
        },
        # 2. Group by the specific n-gram and add unique file hashes to a list
        {
            "$group": {
                "_id": "$ngrams",
                "hashes": {"$addToSet": "$hash"}
            }
        },
        # 3. Reshape the document to match our desired target structure
        {
            "$project": {
                "_id": 0,          # Suppress the default MongoDB _id
                "ngram": "$_id",   # Map the grouped _id back to 'ngram'
                "hashes": 1        # Keep the hashes array
            }
        },
        # 4. Output the results directly into the 'inverted' collection (overwrites existing)
        {
            "$out": "inverted"
        }
    ]
    
    # Execute the aggregation pipeline
    features_col.aggregate(pipeline)
    
    # Create an index on the new collection for fast lookups
    inverted_col.create_index("ngram")
    print("[+] Inverted Index Built.")

# The function is searching for the files inside the inverted index collection
def search_inv(database, target_hash):
    # Search for candidates sharing n-grams using the inverted index.
    target_doc = database["features"].find_one({"hash": target_hash})
    if not target_doc:
        return set()
    
    ngrams = target_doc["ngrams"]
    candidates = set()
    
    # Find all files containing these n-grams
    matches = database["inverted"].find({"ngram": {"$in": ngrams}})
    for match in matches:
        for file_hash in match["hashes"]:
            if file_hash != target_hash:
                candidates.add(file_hash)
                
    return candidates

# ---------------------------------------------------------
# LOCALITY-SENSITIVE HASHING (LSH) METHOD
# ---------------------------------------------------------
BANDS = 30
ROWS = 5
NUM_HASHES = BANDS * ROWS
PRIME = 4294967291

# Generate a family of MinHash functions randomly once
random.seed(42) # Seeded for consistent testing
ALPHAS = [random.randint(1, PRIME - 1) for _ in range(NUM_HASHES)]
BETAS = [random.randint(0, PRIME - 1) for _ in range(NUM_HASHES)]

def compute_minhashes(ngrams):
    minhashes = []
    # Evaluate hash family: (alpha * x + beta) % PRIME
    for i in range(NUM_HASHES):
        a, b = ALPHAS[i], BETAS[i]
        min_h = min((a * ng + b) % PRIME for ng in ngrams) if ngrams else 0
        minhashes.append(min_h)
    return minhashes

def build_lsh(database):
    print("[*] Building LSH Collection...")
    features_col = database["features"]
    lsh_col = database["lsh"]
    
    lsh_col.drop()
    docs_to_insert = []
    
    for doc in features_col.find():
        minhashes = compute_minhashes(doc.get("ngrams", []))
        
        lsh_doc = {"hash": doc["hash"]}
        # Group into bands and hash the rows for each band
        for i in range(BANDS):
            band_rows = tuple(minhashes[i * ROWS : (i + 1) * ROWS])
            # Hash the tuple to create a distinct band bucket signature
            lsh_doc[f"b{i:02d}"] = hash(band_rows) 
            
        docs_to_insert.append(lsh_doc)
        
    if docs_to_insert:
        lsh_col.insert_many(docs_to_insert)
        
    # Create indexes on hash and all band fields
    lsh_col.create_index("hash")
    for i in range(BANDS):
        lsh_col.create_index(f"b{i:02d}")
        
    print("[+] LSH Collection Built and Indexed.")

# The function uses the LSH method in order to search inside the collection
def search_lsh(database, target_hash):
    # Searches for similar items using the LSH bands.
    target_doc = database["lsh"].find_one({"hash": target_hash})
    if not target_doc:
        return set()
    
    candidates = set()
    or_conditions = [{f"b{i:02d}": target_doc[f"b{i:02d}"]} for i in range(BANDS)]
    
    # Find any document matching AT LEAST one band
    matches = database["lsh"].find({"$or": or_conditions})
    for match in matches:
        if match["hash"] != target_hash:
            candidates.add(match["hash"])
            
    return candidates

# ---------------------------------------------------------------
# COMPARISON METRICS FOR DIFFERENT SEARCHING AND INDEXING METHODS
# ---------------------------------------------------------------

# Map Reduce VS LSH
def compare_techniques(database, thresholds=[0.7, 0.5]):
    print("\n[*] Comparing Inverted Index vs LSH...")
    features_col = database["features"]
    all_hashes = [doc["hash"] for doc in features_col.find()]
    
    for threshold in thresholds:
        print(f"\n--- Threshold: {threshold*100}% ---")
        
        # 1. Inverted Index Profiling
        inv_start = time.time()
        inv_jaccard_count = 0
        inv_pairs = set()
        
        for h1 in all_hashes:
            candidates = search_inv(database, h1)
            for h2 in candidates:
                # Ensure we only check pairs once (h1 < h2)
                if h1 < h2:
                    inv_jaccard_count += 1
                    sim = similarity_between_2_files(database["features"], h1, h2)
                    if sim >= threshold:
                        inv_pairs.add((h1, h2))
        
        inv_time = time.time() - inv_start
        print(f"Inverted Index -> Pairs found: {len(inv_pairs)}, Jaccard computations: {inv_jaccard_count}, Time: {inv_time:.4f}s")
        
        # 2. LSH Profiling
        lsh_start = time.time()
        lsh_jaccard_count = 0
        lsh_pairs = set()
        
        for h1 in all_hashes:
            candidates = search_lsh(database, h1)
            for h2 in candidates:
                if h1 < h2:
                    lsh_jaccard_count += 1
                    sim = similarity_between_2_files(database["features"], h1, h2)
                    if sim >= threshold:
                        lsh_pairs.add((h1, h2))
                        
        lsh_time = time.time() - lsh_start
        print(f"LSH -> Pairs found: {len(lsh_pairs)}, Jaccard computations: {lsh_jaccard_count}, Time: {lsh_time:.4f}s")

# ---------------------------------------------------------
# PRIMITIVES OF MORE COMPLEX SEARCHING AND INDEXING METHODS
# ---------------------------------------------------------

# Jaccard Similarity Formula Implementation
def jaccard_similarity(set_x, set_y):
    intersection = len(set_x.intersection(set_y))
    union = len(set_x.union(set_y))
    return intersection / union if union > 0 else 0

def analyze_pe_structure(pe, file_name):
    
    # 1. Platform Type
    machine = pe.FILE_HEADER.Machine
    platform = "x86" if machine == 0x014c else "x64" if machine == 0x8664 else "Unknown"
    
    # 2. Number of sections
    num_sections = len(pe.sections)
    
    # 3. Sections with executable code (Check Characteristics flag)
    # IMAGE_SCN_MEM_EXECUTE = 0x20000000
    exec_sections = len([s for s in pe.sections if s.Characteristics & 0x20000000])
    
    # 4. Section containing EntryPoint
    ep = pe.OPTIONAL_HEADER.AddressOfEntryPoint
    ep_section_idx = 0
    ep_pos_ratio = 0
    
    for i, section in enumerate(pe.sections):
        # Check if EP falls within section RVA range
        if section.VirtualAddress <= ep < section.VirtualAddress + section.Misc_VirtualSize:
            ep_section_idx = i + 1
            # 5. Position ratio
            distance = ep - section.VirtualAddress
            ep_pos_ratio = (distance / section.Misc_VirtualSize) * 100
            break

    return {
        "File Name" : file_name,
        "Platform": platform,
        "Total Sections": num_sections,
        "Exec Sections": exec_sections,
        "EP Section Index": ep_section_idx,
        "EP Position %": f"{ep_pos_ratio:.2f}%"
    }

def get_normalized_ngrams(pe, n=8):
    # Determine mode for Capstone
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64 if pe.FILE_HEADER.Machine == 0x8664 else capstone.CS_MODE_32)
    
    opcodes = []
    
    for section in pe.sections:
        if section.Characteristics & 0x20000000: # Executable
            data = section.get_data()

            for insn in md.disasm(data, section.VirtualAddress):
                mnemonic = insn.mnemonic.lower()
                
                # Normalization
                if mnemonic in ['nop', 'int3']: continue
                if mnemonic in ['inc', 'sub']: mnemonic = 'add'
                
                opcodes.append(mnemonic)
                
    # Generate N-Grams and CRC32 hash
    ngrams = set()

    for i in range(len(opcodes) - n + 1):
        window = "-".join(opcodes[i:i+n])
        ngram_hash = zlib.crc32(window.encode()) & 0xFFFFFFFF
        ngrams.add(ngram_hash)
        
    return ngrams

# ---------------------------------------------------------
# PLAGIARISM DETECTION ENGINE FUNCTIONS
# ---------------------------------------------------------

# Calculates the similarity level between 2 files based on the ngrams
def similarity_between_2_files(database, hash1, hash2):
    doc1 = database.find_one({"hash": hash1})
    doc2 = database.find_one({"hash": hash2})

    if not doc1 or not doc2:
        print("Documents not found")
        return 0.0
    
    ngrams_doc1 = set(doc1.get("ngrams", []))
    ngrams_doc2 = set(doc2.get("ngrams", []))
    
    return jaccard_similarity(ngrams_doc1, ngrams_doc2)

# Calculates the similarity between 2 assignments based on the ngrams
def similarity_between_2_student_assignments(database, assign, s1, s2):
    doc1 = database.find_one({"assignment": assign, "studentID": s1})
    doc2 = database.find_one({"assignment": assign, "studentID": s2})

    if not doc1 or not doc2:
        print("Documents not found")
        return 0.0
    
    ngrams1 = set(doc1.get("ngrams", []))
    ngrams2 = set(doc2.get("ngrams", []))
    
    return jaccard_similarity(ngrams1, ngrams2)

# Counts the similar pairs that have a threshold greater than 50% similarity based on the ngrams
def count_similar_pairs(database, threshold=0.5):
    assignments = database.distinct("assignment")
    result = {}
    
    for assign in assignments:
        students = database.distinct("studentID", {"assignment": assign})
        count = 0
        
        for s1, s2 in itertools.combinations(students, 2):
            if similarity_between_2_student_assignments(database, assign, s1, s2) > threshold:
                count += 1
        
        result[assign] = count
    
    return result

# Computes all the similarity permuations
def all_similarities(database):
    similarities = {} 
    assignments = database.distinct("assignment")

    for assign in assignments:
        students = database.distinct("studentID", {"assignment": assign})
        sim_list = []

        for s1, s2 in itertools.combinations(students, 2):
            doc1 = database.find_one({"assignment": assign, "studentID": s1})
            doc2 = database.find_one({"assignment": assign, "studentID": s2})
            if doc1 and doc2:
                ngrams1 = set(doc1.get("ngrams", []))
                ngrams2 = set(doc2.get("ngrams", []))
                sim = jaccard_similarity(ngrams1, ngrams2)
                sim_list.append((s1, s2, sim))

        similarities[assign] = sim_list
    return similarities

# Giving the result of the all_similarities function it will choose 2 random permutations per assignment
# for sampling and impartiality
def sample_pairs_by_interval(similarities, n=2):
    sampled = {}

    candidates = {interval: [] for interval in intervals}

    for assign, sim_list in similarities.items():
        for s1, s2, sim in sim_list:
            for low, high in intervals:
                if low < sim <= high:
                    candidates[(low, high)].append((assign, s1, s2, sim))
                    break

    for interval, pairs in candidates.items():
        random.shuffle(pairs)           # shuffle in-place to randomize order
        sampled[interval] = pairs[:n]   # pick the first n after shuffle
                                        # if > 75 then plagiarism
    return sampled

# ---------------------------------------------------------
# MAIN PROCESSING FUNCTIONS
# ---------------------------------------------------------

# Main function for folder analysis, it analizes all the files inside a folder
# calculates the ngrams and a hash of the file name. It also puts all this data
# inside a new MongoDB collection
# e.g. python .\PE_Extractor.py /path/to/folder
def analyze_folder(path):
    file_names = []

    all_sim_pairs = {}

    hash1 = '74a82f3fb079011c8bbf1b96119c34a8a8f255925826a1d85d260ac9f74b8bba'
    hash2 = '27462358518b63ad3def56acecb1bf1aa5b0cb8ac7386f50e8cfe4fb3c12cde9'

    ngram_counter = Counter()

    frequency_limit = 30

    databaseClient = DBClient()
    database = databaseClient.getDB("Lab5")

    raw_collection = database["features_raw"]
    filtered_collection = database["features"]

    if raw_collection == None or filtered_collection == None:
        if raw_collection == None:
            for dir in path:
                folder = Path(dir)

                for file in folder.rglob("*"):
                    if file.is_file():
                        parts = re.split(r"[_.]", file.name)
                        file_names.append({
                            "assignment" : parts[0],
                            "studentID" : parts[1],
                            "hash" : sha256(str(file).encode('utf-8')).hexdigest(),
                            "ngrams" : list(get_normalized_ngrams(pefile.PE(file)))
                            })
            if file_names:
                DBClient.insert("Lab5", "features_raw", file_names)

        if filtered_collection == None:
            for doc in raw_collection.find():
                ngram_counter.update(set(doc["ngrams"]))

            ngrams_to_remove = {ng for ng, count in ngram_counter.items() if count > frequency_limit}

            for doc in raw_collection.find():
                filtered_ngrams = [ng for ng in doc["ngrams"] if ng not in ngrams_to_remove]
                
                new_doc = {
                    "assignment": doc["assignment"],
                    "studentID": doc["studentID"],
                    "hash": doc["hash"],
                    "ngrams": filtered_ngrams
                }
        
                filtered_collection.insert_one(new_doc)

    print(similarity_between_2_files(raw_collection, hash1, hash2))
    print(similarity_between_2_student_assignments(filtered_collection, 'a01', 's0001', 's0002'))

    print("There are", count_similar_pairs(raw_collection), "similar pairs of assignments in the raw collection")
    print("There are", count_similar_pairs(filtered_collection), "similar pairs of assignments in the filtered collection")

    all_sim_pairs = all_similarities(filtered_collection)
    print("The sim pairs are:", all_sim_pairs)

    print("The chosed pairs are:", sample_pairs_by_interval(all_sim_pairs))

    # Build Inverted Index and LSH Databases
    build_inverted_index_map_reduce(database)
    build_inverted_index_aggregation_pipeline(database)
    build_lsh(database)
    
    # Run Comparison
    compare_techniques(database, thresholds=[0.7, 0.5])

# Main function for file analysis, the file names should be directily inputed
# from the command line in order to trigger this function
# e.g. python .\PE_Extractor.py npp.6.2.3.exe npp.6.9.exe npp.7.5.6.exe npp.7.6.3.exe npp.8.2.exe npp.8.3.3.exe > out.txt
def analyze_files(analyzed_file):
    pe_file_headers = []
    pe = {}
    ngrams = {}

    for value in analyzed_file:
        pe[value] = pefile.PE(value)

    for key in pe.keys():
        pe_file_headers.append(analyze_pe_structure(pe[key], key))
        ngrams[key] = get_normalized_ngrams(pe[key])

    print("The analysis of the PE header sections:")
    for row in pe_file_headers:
        print("")
        for key, value in row.items():
            print(f"{key} : {value}")

    for key, value in ngrams.items():
        print("")
        print("The ngrams for the file:", key)
        print(value)

    for (ver1, tags1), (ver2, tags2) in itertools.combinations(ngrams.items(), 2):
        score = jaccard_similarity(tags1, tags2)
        print(f"Similarity between {ver1} and {ver2}: {score*100:.4f}%")

# The defacto main function
analyzed_file = []
analyzed_folders = []

for value in sys.argv[1:]:
    if Path(value).is_file():
        analyzed_file.append(value)
    else:
        analyzed_folders.append(value)

if len(analyzed_file) > 0:
    analyze_files(analyzed_file)

if len(analyzed_folders) > 0:
    analyze_folder(analyzed_folders)
