from webdav3.client import Client
import os
from dotenv import load_dotenv
import shutil

load_dotenv()

# Στοιχεία σύνδεσης WebDAV για το GRAFIS/Nextcloud
options = {
    'webdav_hostname': os.getenv("WEBDAV_HOSTNAME"),
    'webdav_login':    os.getenv("WEBDAV_LOGIN"),
    'webdav_password': os.getenv("WEBDAV_PASSWORD"),
}

client = Client(options)
LOCAL_DOCS_DIR = "./docs"

# Σύνολο για την αποθήκευση όλων των ενεργών τοπικών μονοπατιών που αντιστοιχούν στο GRAFIS
remote_found_paths = set()

def normalize_path(path: str) -> str:
    """Επιστρέφει το απόλυτο, κανονικοποιημένο μονοπάτι για ασφαλή σύγκριση."""
    return os.path.normpath(os.path.abspath(path))

def download_recursive(remote_folder: str, local_folder: str):
    """
    Διατρέχει αναδρομικά όλους τους υποφακέλους στο GRAFIS 
    και κατεβάζει όλα τα αρχεία διατηρώντας τη δομή φακέλων.
    """
    # Δημιουργία του τοπικού φακέλου αν δεν υπάρχει
    os.makedirs(local_folder, exist_ok=True)

    try:
        # Λήψη λίστας περιεχομένων του απομακρυσμένου φακέλου
        items = client.list(remote_folder)
    except Exception as e:
        print(f"⚠️ Σφάλμα κατά την ανάγνωση του φακέλου {remote_folder}: {e}")
        return

    for item in items:
        # Το WebDAV client επιστρέφει σχετικό path ή όνομα
        # Καθαρίζουμε το path για να μην έχουμε διπλά slashes
        clean_item = item.strip("/")
        
        # Αγνοούμε την αναφορά στον ίδιο τον τρέχοντα φάκελο
        if not clean_item or clean_item == os.path.basename(remote_folder.strip("/")):
            continue

        # Σχηματισμός απομακρυσμένου και τοπικού μονοπατιού
        item_name = os.path.basename(clean_item)
        remote_path = os.path.join(remote_folder, item_name).replace("\\", "/")
        local_path = os.path.join(local_folder, item_name)

        # Έλεγχος αν το στοιχείο είναι φάκελος (στο WebDAV οι φάκελοι τελειώνουν σε '/')
        is_dir = item.endswith("/") or client.is_dir(remote_path)

        if is_dir:
            print(f"📁 Είσοδος στον υποφάκελο: {remote_path}")
            # Αναδρομική κλήση για τον υποφάκελο
            download_recursive(remote_path, local_path)
        else:
            # Φιλτράρισμα: Κατεβάζουμε μόνο υποστηριζόμενα έγγραφα
            if item_name.endswith(('.pdf', '.docx', '.doc', '.txt', '.md')):
                print(f"📥 Συγχρονισμός αρχείου: {remote_path} ➔ {local_path}")
                
                # Καταγράφουμε το αρχείο ως ενεργό στο set
                remote_found_paths.add(normalize_path(local_path))
                
                # Κατέβασμα αρχείου
                if not os.path.exists(local_path):
                    print(f"📥 Νέο αρχείο: {remote_path} ➔ {local_path}")
                try:
                    client.download_sync(remote_path=remote_path, local_path=local_path)
                except Exception as download_err:
                    print(f"❌ Αποτυχία λήψης {remote_path}: {download_err}")

def cleanup_deleted_files():
    """
    Σαρώνει τον τοπικό φάκελο `./docs` και διαγράφει οτιδήποτε
    δεν υπάρχει πλέον στο GRAFIS.
    """
    print("🧹 Έλεγχος για διαγραμμένα αρχεία/φακέλους στο GRAFIS...")
    
    # Πάντα κρατάμε τον ριζικό φάκελο ./docs
    remote_found_paths.add(normalize_path(LOCAL_DOCS_DIR))

    # 1. Πρώτο πέρασμα: Διαγραφή ΜΟΝΟ των αρχείων που δεν υπάρχουν στο cloud
    for root, dirs, files in os.walk(LOCAL_DOCS_DIR):
        for file in files:
            full_path = normalize_path(os.path.join(root, file))
            if full_path not in remote_found_paths:
                print(f"🗑️ Διαγραφή αρχείου (αφαιρέθηκε από GRAFIS): {full_path}")
                try:
                    os.remove(full_path)
                except Exception as e:
                    print(f"❌ Σφάλμα κατά τη διαγραφή αρχείου {full_path}: {e}")

    # 2. Δεύτερο πέρασμα: Διαγραφή ΜΟΝΟ των ΑΔΕΙΩΝ φακέλων που δεν υπάρχουν στο cloud
    for root, dirs, files in os.walk(LOCAL_DOCS_DIR, topdown=False):
        for d in dirs:
            full_path = normalize_path(os.path.join(root, d))
            if full_path not in remote_found_paths:
                # Χρησιμοποιούμε os.rmdir που σβήνει ΜΟΝΟ αν ο φάκελος είναι άδειος
                try:
                    os.rmdir(full_path)
                    print(f"🗑️ Διαγραφή άδειου φακέλου (αφαιρέθηκε από GRAFIS): {full_path}")
                except OSError:
                    # Αν ο φάκελος περιέχει ακόμα αρχεία, το os.rmdir θα πετάξει OSError 
                    # και θα προσπεράσει με ασφάλεια χωρίς να σβήσει τίποτα!
                    pass

def sync_from_grafis(remote_root_folder="dipe-chatbot"):
    """
    Ξεκινάει τον συγχρονισμό από τον αρχικό φάκελο (π.χ. 'documents').
    """
    print(f"🔄 Έναρξη πλήρους συγχρονισμού από το GRAFIS (Φάκελος: '{remote_root_folder}')...")
    
    # 1. Κατέβασμα & Καταγραφή ενεργών αρχείων
    remote_found_paths.clear()
    download_recursive(remote_root_folder, LOCAL_DOCS_DIR)
    
    # 2. Διαγραφή όσων αφαιρέθηκαν από το GRAFIS
    cleanup_deleted_files()
    
    print("✅ Ο συγχρονισμός και η εκκαθάριση ολοκληρώθηκαν!")

if __name__ == "__main__":
    sync_from_grafis()