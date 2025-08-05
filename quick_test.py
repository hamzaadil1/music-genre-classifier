"""
Quick Test Script for Individual Files
Use this to test specific audio files and verify results
"""

import os
import sys
from predict import GenrePredictor
from config import RAW_DATA_DIR, GENRES

def test_file_from_dataset(genre, file_number=0):
    """Test a specific file from the dataset"""
    genre_path = os.path.join(RAW_DATA_DIR, genre)
    
    if not os.path.exists(genre_path):
        print(f"❌ Genre folder not found: {genre}")
        return
    
    files = [f for f in os.listdir(genre_path) if f.endswith('.wav')]
    
    if file_number >= len(files):
        print(f"❌ File number {file_number} not found. Available files: 0-{len(files)-1}")
        return
    
    file_path = os.path.join(genre_path, files[file_number])
    test_specific_file(file_path, genre)

def test_specific_file(file_path, expected_genre=None):
    """Test any specific audio file"""
    print(f"\n🎵 TESTING: {os.path.basename(file_path)}")
    print("=" * 50)
    
    if not os.path.exists(file_path):
        print("❌ File not found!")
        return
    
    try:
        predictor = GenrePredictor()
        
        # Get prediction
        predicted_genre, confidence = predictor.predict_genre(file_path)
        probabilities = predictor.get_genre_probabilities(file_path)
        
        print(f"🎯 Predicted Genre: {predicted_genre}")
        print(f"🎯 Confidence: {confidence:.3f}")
        
        if expected_genre:
            is_correct = predicted_genre.lower() == expected_genre.lower()
            status = "✅ CORRECT" if is_correct else "❌ WRONG"
            print(f"🎯 Expected: {expected_genre}")
            print(f"🎯 Result: {status}")
            
            if not is_correct:
                print(f"⚠️  The model predicted '{predicted_genre}' but expected '{expected_genre}'")
        
        print("\n📊 All Genre Probabilities:")
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        
        for i, (genre, prob) in enumerate(sorted_probs):
            # Create visual bar
            bar_length = int(prob * 40)
            bar = "█" * bar_length + "░" * (40 - bar_length)
            
            # Add ranking emoji
            rank_emoji = ["🥇", "🥈", "🥉"] if i < 3 else ["📍"]
            emoji = rank_emoji[0] if i < len(rank_emoji) else "📍"
            
            print(f"  {emoji} {genre:12}: {prob:.3f} |{bar}| {prob*100:.1f}%")
            
    except Exception as e:
        print(f"❌ Error during prediction: {e}")

def test_random_samples():
    """Test random samples from each genre"""
    import random
    
    print("🎲 TESTING RANDOM SAMPLES FROM EACH GENRE")
    print("=" * 60)
    
    total_correct = 0
    total_tested = 0
    
    for genre in GENRES:
        genre_path = os.path.join(RAW_DATA_DIR, genre)
        
        if not os.path.exists(genre_path):
            print(f"❌ Skipping {genre} - folder not found")
            continue
        
        files = [f for f in os.listdir(genre_path) if f.endswith('.wav')]
        
        if not files:
            print(f"❌ No audio files found in {genre}")
            continue
        
        # Test 3 random files from each genre
        test_files = random.sample(files, min(3, len(files)))
        
        print(f"\n🎵 Testing {genre.upper()}:")
        genre_correct = 0
        
        for file_name in test_files:
            file_path = os.path.join(genre_path, file_name)
            
            try:
                predictor = GenrePredictor()
                predicted_genre, confidence = predictor.predict_genre(file_path)
                
                is_correct = predicted_genre.lower() == genre.lower()
                if is_correct:
                    genre_correct += 1
                    total_correct += 1
                
                status = "✅" if is_correct else "❌"
                print(f"  {status} {file_name[:20]:20} → {predicted_genre:10} (conf: {confidence:.3f})")
                
                total_tested += 1
                
            except Exception as e:
                print(f"  ❌ Error with {file_name}: {e}")
        
        genre_accuracy = (genre_correct / len(test_files)) * 100
        print(f"  📊 {genre} accuracy: {genre_accuracy:.1f}% ({genre_correct}/{len(test_files)})")
    
    if total_tested > 0:
        overall_accuracy = (total_correct / total_tested) * 100
        print(f"\n🎯 OVERALL ACCURACY: {overall_accuracy:.1f}% ({total_correct}/{total_tested})")
        
        if overall_accuracy >= 80:
            print("🎉 EXCELLENT performance!")
        elif overall_accuracy >= 70:
            print("👍 GOOD performance!")
        elif overall_accuracy >= 60:
            print("⚠️ FAIR performance - room for improvement")
        else:
            print("❌ POOR performance - model needs work")

def main():
    """Main function with interactive menu"""
    if len(sys.argv) > 1:
        # Command line usage
        file_path = sys.argv[1]
        expected_genre = sys.argv[2] if len(sys.argv) > 2 else None
        test_specific_file(file_path, expected_genre)
        return
    
    # Interactive menu
    print("🎵 MUSIC GENRE CLASSIFICATION - QUICK TEST")
    print("=" * 50)
    print("1. Test a specific file from dataset")
    print("2. Test your own audio file")
    print("3. Test random samples from all genres")
    print("4. Exit")
    
    while True:
        choice = input("\nChoose an option (1-4): ").strip()
        
        if choice == '1':
            print("\nAvailable genres:", ", ".join(GENRES))
            genre = input("Enter genre name: ").strip().lower()
            
            if genre not in [g.lower() for g in GENRES]:
                print("❌ Invalid genre!")
                continue
            
            try:
                file_num = int(input("Enter file number (0-99): "))
                test_file_from_dataset(genre, file_num)
            except ValueError:
                print("❌ Invalid file number!")
        
        elif choice == '2':
            file_path = input("Enter full path to audio file: ").strip()
            expected = input("Enter expected genre (optional): ").strip()
            expected = expected if expected else None
            test_specific_file(file_path, expected)
        
        elif choice == '3':
            test_random_samples()
        
        elif choice == '4':
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice!")

if __name__ == "__main__":
    main()
