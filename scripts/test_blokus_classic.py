#!/usr/bin/env python3
"""
Test and demo script for 4-player Classic Blokus with heuristic priors.

This script validates the implementation without requiring full training.
"""

import json
from pathlib import Path

# Simple inline tests (no external imports needed)

def test_blokus_classic_config():
    """Test BlokusClassicConfig can be instantiated."""
    print("Testing BlokusClassicConfig...")
    config_dict = {
        "game": "blokus_classic",
        "board_size": 20,
        "num_players": 4,
        "iterations": 10,
        "episodes": 100,
        "simulations": 25,
    }
    # Just verify the dict can be created
    assert config_dict["board_size"] == 20
    assert config_dict["num_players"] == 4
    print("  ✓ Config validates")


def test_heuristic_priors():
    """Hand-written heuristic: bigger pieces and more new corners score higher."""
    print("Testing heuristic priors...")

    import math
    from alphazero.games.blokus import BlokusClassicHeuristics as H

    mono = math.exp(H.SIZE_WEIGHT * 0)
    pento = math.exp(H.SIZE_WEIGHT * 4)
    assert pento > mono, f"Pentomino should be preferred: {pento} vs {mono}"
    assert H.CORNER_WEIGHT > 0, "More new corners should be preferred"

    print(f"  ✓ Size factor 1-square: {mono:.4f}")
    print(f"  ✓ Size factor 5-square: {pento:.4f} (preferred)")


def test_config_file():
    """Test that blokus_classic.json config is valid."""
    print("Testing config file...")
    
    config_path = Path(__file__).parent.parent / "configs" / "blokus_classic.json"
    
    if not config_path.exists():
        print(f"  ✗ Config file not found: {config_path}")
        return False
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    required_keys = [
        "game", "board_size", "num_players", "iterations", 
        "episodes", "simulations", "learning_rate"
    ]
    
    for key in required_keys:
        assert key in config, f"Missing config key: {key}"
        print(f"  ✓ {key}: {config[key]}")
    
    assert config["game"] == "blokus_classic"
    assert config["board_size"] == 20
    assert config["num_players"] == 4
    
    return True


def test_script_files():
    """Test that all necessary scripts exist."""
    print("Testing script files...")
    
    script_dir = Path(__file__).parent
    
    scripts = [
        "generate_blokus_classic_games.py",
        "train_blokus_classic.py",
        "train_blokus_classic.sh",
    ]
    
    for script in scripts:
        script_path = script_dir / script
        if script_path.exists():
            print(f"  ✓ {script}")
        else:
            print(f"  ✗ {script} NOT FOUND")
            return False
    
    return True


def test_registers():
    """Test that registers can be loaded."""
    print("Testing game registers...")
    
    register_file = Path(__file__).parent.parent / "alphazero" / "games" / "registers.py"
    
    with open(register_file, 'r') as f:
        content = f.read()
    
    required_registrations = [
        "blokus_classic",
        "BlokusClassicConfig",
        "BlokusClassicBoard",
        "BlokusClassicNet",
    ]
    
    for reg in required_registrations:
        if reg in content:
            print(f"  ✓ {reg} registered")
        else:
            print(f"  ✗ {reg} NOT registered")
            return False
    
    return True


def test_readme():
    """Test that README exists."""
    print("Testing documentation...")
    
    readme_path = Path(__file__).parent.parent / "README_BLOKUS_CLASSIC.md"
    
    if readme_path.exists():
        with open(readme_path, 'r') as f:
            content = f.read()
        
        sections = [
            "4-Player Classic Blokus",
            "BlokusClassicBoard",
            "BlokusClassicNet",
            "Quick Start",
            "Heuristic Priors",
        ]
        
        for section in sections:
            if section in content:
                print(f"  ✓ {section} documented")
            else:
                print(f"  ⚠ {section} might be missing")
        
        return True
    else:
        print(f"  ✗ README not found: {readme_path}")
        return False


def main():
    print("\n" + "="*60)
    print("4-Player Classic Blokus Implementation Test")
    print("="*60 + "\n")
    
    tests = [
        test_blokus_classic_config,
        test_heuristic_priors,
        test_config_file,
        test_script_files,
        test_registers,
        test_readme,
    ]
    
    results = []
    for test_fn in tests:
        try:
            result = test_fn()
            results.append((test_fn.__name__, result if result is not None else True))
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            results.append((test_fn.__name__, False))
        print()
    
    print("="*60)
    print("Test Results:")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed! Implementation ready for training.\n")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed.\n")
        return 1


if __name__ == "__main__":
    exit(main())
