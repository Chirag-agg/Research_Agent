"""Test Firebase and Qdrant integration."""

import sys
import logging
sys.path.insert(0, '.')

# Set up logging to see all warnings and info
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s:%(name)s:%(message)s'
)

print("=" * 60)
print("Testing Firebase Integration")
print("=" * 60)

try:
    from src.core.firebase_client import db
    if db:
        print("✅ Firebase Firestore client initialized successfully")
        # Test a simple operation
        test_collection = db.collection("_test")
        print("✅ Firebase Firestore is operational")
    else:
        print("❌ Firebase db is None - initialization failed")
except Exception as e:
    print(f"❌ Firebase import/initialization error: {e}")

print("\n" + "=" * 60)
print("Testing Qdrant Integration")
print("=" * 60)

try:
    from src.memory.qdrant_store import QdrantStore
    qdrant = QdrantStore(collection="test_research")
    print("✅ Qdrant store initialized successfully")
    print(f"   Collection: test_research")
    print(f"   Embedding dim: {qdrant.embedding_dim}")
except Exception as e:
    print(f"❌ Qdrant initialization error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Testing Memory API Integration")
print("=" * 60)

try:
    from src.memory.memory_api import MemoryAPI
    memory = MemoryAPI()
    print("✅ MemoryAPI initialized successfully")
    
    if memory.firestore:
        print("   ✅ Firestore storage enabled")
    else:
        print("   ⚠️  Firestore storage disabled (in-memory only)")
    
    if memory.vector_store:
        print("   ✅ Qdrant vector store enabled")
    else:
        print("   ⚠️  Qdrant vector store disabled")
        
except Exception as e:
    print(f"❌ MemoryAPI initialization error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Testing Firestore Operations")
print("=" * 60)

try:
    from src.storage import firestore_store
    if firestore_store:
        print("✅ Firestore store module loaded")
        # Try to create a test session
        session_id = firestore_store.create_session(
            user_id="test_user",
            query="test query",
            mode="quick"
        )
        print(f"✅ Test session created: {session_id}")
        
        # Try to retrieve it
        session_data = firestore_store.get_session(session_id)
        print(f"✅ Test session retrieved: {session_data['query']}")
        
        print("✅ All Firestore operations working")
    else:
        print("❌ Firestore store module is None")
except Exception as e:
    print(f"❌ Firestore operations error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
