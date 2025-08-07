#!/usr/bin/env python3
"""
Test script for Neural Control Demo

Quick validation test before running the full demo
"""

import sys
import os
import traceback

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_imports():
    """Test all required imports"""
    print("🔍 Testing imports...")
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
        
        import matplotlib.pyplot as plt
        print("✅ Matplotlib imported successfully")
        
        from system_model import SystemModel
        print("✅ SystemModel imported successfully")
        
        from controller_network import ControllerNetwork
        print("✅ ControllerNetwork imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error during imports: {e}")
        print(traceback.format_exc())
        return False

def test_system_model():
    """Test SystemModel functionality"""
    print("\n🔍 Testing SystemModel...")
    
    try:
        from system_model import SystemModel
        
        # Create system
        system = SystemModel()
        print("✅ SystemModel created")
        
        # Test step
        y, z = system.step(1.0, 0.1)
        print(f"✅ System step: y={y:.4f}, z={z:.4f}")
        
        # Test state
        state = system.get_state()
        print(f"✅ System state: {state}")
        
        return True
        
    except Exception as e:
        print(f"❌ SystemModel test failed: {e}")
        print(traceback.format_exc())
        return False

def test_controller_network():
    """Test ControllerNetwork functionality"""
    print("\n🔍 Testing ControllerNetwork...")
    
    try:
        from controller_network import ControllerNetwork
        import numpy as np
        
        # Create controller
        controller = ControllerNetwork(
            input_dim=5,
            output_dim=2,
            hidden_layers=[32, 16]
        )
        print("✅ ControllerNetwork created")
        
        # Test prediction
        X_test = np.random.random((1, 5)).astype(np.float32)
        prediction = controller.predict(X_test)
        print(f"✅ Prediction shape: {prediction.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ ControllerNetwork test failed: {e}")
        print(traceback.format_exc())
        return False

def test_demo_integration():
    """Test demo integration"""
    print("\n🔍 Testing demo integration...")
    
    try:
        from neural_control_demo import NeuralControlDemo
        
        # Create demo (initialization only)
        demo = NeuralControlDemo()
        print("✅ Demo initialized successfully")
        
        # Test data generation (small sample)
        X, y = demo.generate_training_data(num_samples=10)
        print(f"✅ Data generation: X shape {X.shape}, y shape {y.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Demo integration test failed: {e}")
        print(traceback.format_exc())
        return False

def main():
    """Run all tests"""
    print("🧪 Neural Control Demo - Quick Test")
    print("="*50)
    
    tests = [
        ("Imports", test_imports),
        ("SystemModel", test_system_model),
        ("ControllerNetwork", test_controller_network),
        ("Demo Integration", test_demo_integration)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("📋 TEST SUMMARY")
    print("="*50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
        if result:
            passed += 1
    
    print(f"\n📊 Results: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! Demo is ready to run.")
        print("\n💡 Run the full demo with:")
        print("python demo/neural_control_demo.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    print("="*50)

if __name__ == "__main__":
    main()
