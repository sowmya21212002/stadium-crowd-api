from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)  # Enable CORS for MIT App Inventor

# Load models and artifacts
print("Loading models...")
occupancy_model = joblib.load('occupancy_model.pkl')
tickets_model = joblib.load('tickets_model.pkl')
scaler = joblib.load('scaler.pkl')

with open('label_encoders.json', 'r') as f:
    encoders = json.load(f)

with open('feature_columns.json', 'r') as f:
    feature_cols = json.load(f)

with open('model_metadata.json', 'r') as f:
    metadata = json.load(f)

print("✓ Models loaded successfully!")

# Helper function to encode categorical values
def encode_categorical(value, category_name):
    """Encode categorical value using saved encoders"""
    if value in encoders[category_name]:
        return encoders[category_name].index(value)
    else:
        return 0  # Default to first category if not found

# Helper function to calculate derived features
def calculate_derived_features(data):
    """Calculate derived features from input data"""
    data['Total_Team_Rating'] = data['Team_1_Rating'] + data['Team_2_Rating']
    
    high_importance = ['Final', 'World_Cup', 'Series_Decider', 'Qualifier', 'Eliminator']
    data['Is_High_Importance'] = 1 if data['Match_Importance'] in high_importance else 0
    
    data['Price_to_Capacity_Ratio'] = data['Base_Price'] / data['Zone_Capacity']
    data['Venue_Star_Interaction'] = data['Venue_Popularity'] * data['Star_Impact_Score']
    
    return data

@app.route('/')
def home():
    """API home endpoint"""
    return jsonify({
        'status': 'active',
        'message': 'Stadium Crowd Distribution API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Predict occupancy for a match',
            '/optimize': 'POST - Get optimized prices for all zones',
            '/simulate': 'POST - Simulate crowd distribution',
            '/metadata': 'GET - Get model information'
        }
    })

@app.route('/metadata')
def get_metadata():
    """Return model metadata"""
    return jsonify(metadata)

@app.route('/predict', methods=['POST'])
def predict_occupancy():
    """
    Predict occupancy rate and tickets sold for a match zone
    
    Expected JSON input:
    {
        "Is_Weekend": 1,
        "Match_Type": "IPL",
        "Match_Format": "T20",
        "Venue": "Wankhede Stadium, Mumbai",
        "Venue_Popularity": 10,
        "Team_1": "Mumbai Indians",
        "Team_2": "Chennai Super Kings",
        "Team_1_Rating": 9,
        "Team_2_Rating": 9,
        "Avg_Team_Rating": 9.0,
        "Has_Star_Players": 1,
        "Star_Impact_Score": 0.95,
        "Match_Importance": "Final",
        "Zone": "Premium",
        "Zone_Capacity": 5000,
        "Base_Price": 4000
    }
    """
    try:
        data = request.json
        
        # Calculate derived features
        data = calculate_derived_features(data)
        
        # Encode categorical features
        data['Match_Type_encoded'] = encode_categorical(data['Match_Type'], 'Match_Type')
        data['Match_Format_encoded'] = encode_categorical(data['Match_Format'], 'Match_Format')
        data['Venue_encoded'] = encode_categorical(data['Venue'], 'Venue')
        data['Match_Importance_encoded'] = encode_categorical(data['Match_Importance'], 'Match_Importance')
        data['Zone_encoded'] = encode_categorical(data['Zone'], 'Zone')
        
        # Create feature vector
        features = [data[col] for col in feature_cols]
        features_scaled = scaler.transform([features])
        
        # Predict
        predicted_occupancy = float(occupancy_model.predict(features_scaled)[0])
        predicted_tickets = int(tickets_model.predict(features_scaled)[0])
        
        # Determine pricing action
        if predicted_occupancy > 85:
            action = "INCREASE_PRICE"
            recommended_multiplier = 1.20
            reason = "High demand expected - increase price to control crowd"
        elif predicted_occupancy < 65:
            action = "DECREASE_PRICE"
            recommended_multiplier = 0.85
            reason = "Low demand expected - decrease price to attract buyers"
        else:
            action = "MAINTAIN_PRICE"
            recommended_multiplier = 1.0
            reason = "Optimal demand - maintain current price"
        
        recommended_price = int(data['Base_Price'] * recommended_multiplier)
        expected_revenue = predicted_tickets * recommended_price
        
        return jsonify({
            'success': True,
            'predictions': {
                'occupancy_rate': round(predicted_occupancy, 2),
                'tickets_sold': predicted_tickets,
                'expected_revenue': expected_revenue
            },
            'pricing_recommendation': {
                'action': action,
                'reason': reason,
                'current_price': data['Base_Price'],
                'recommended_price': recommended_price,
                'price_change_percent': round((recommended_multiplier - 1) * 100, 1)
            },
            'match_info': {
                'match_type': data['Match_Type'],
                'teams': f"{data['Team_1']} vs {data['Team_2']}",
                'zone': data['Zone'],
                'has_stars': bool(data['Has_Star_Players'])
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/optimize', methods=['POST'])
def optimize_all_zones():
    """
    Optimize prices for all zones in a match
    
    Expected JSON input:
    {
        "Match_Type": "IPL",
        "Match_Format": "T20",
        "Is_Weekend": 1,
        "Venue": "Wankhede Stadium, Mumbai",
        "Venue_Popularity": 10,
        "Team_1": "Mumbai Indians",
        "Team_2": "Chennai Super Kings",
        "Team_1_Rating": 9,
        "Team_2_Rating": 9,
        "Avg_Team_Rating": 9.0,
        "Has_Star_Players": 1,
        "Star_Impact_Score": 0.95,
        "Match_Importance": "Final"
    }
    """
    try:
        match_data = request.json
        
        # Zone configurations
        zones_config = {
            'Premium': {'capacity': 5000, 'base_price': 4000},
            'VIP': {'capacity': 2000, 'base_price': 7000},
            'Upper_Deck': {'capacity': 15000, 'base_price': 1500},
            'Lower_Deck': {'capacity': 10000, 'base_price': 2500},
            'Corporate_Box': {'capacity': 1000, 'base_price': 12000}
        }
        
        results = []
        total_predicted_tickets = 0
        total_revenue = 0
        
        for zone_name, zone_info in zones_config.items():
            # Prepare zone-specific data
            zone_data = match_data.copy()
            zone_data['Zone'] = zone_name
            zone_data['Zone_Capacity'] = zone_info['capacity']
            zone_data['Base_Price'] = zone_info['base_price']
            
            # Calculate derived features
            zone_data = calculate_derived_features(zone_data)
            
            # Encode categorical features
            zone_data['Match_Type_encoded'] = encode_categorical(zone_data['Match_Type'], 'Match_Type')
            zone_data['Match_Format_encoded'] = encode_categorical(zone_data['Match_Format'], 'Match_Format')
            zone_data['Venue_encoded'] = encode_categorical(zone_data['Venue'], 'Venue')
            zone_data['Match_Importance_encoded'] = encode_categorical(zone_data['Match_Importance'], 'Match_Importance')
            zone_data['Zone_encoded'] = encode_categorical(zone_data['Zone'], 'Zone')
            
            # Create feature vector
            features = [zone_data[col] for col in feature_cols]
            features_scaled = scaler.transform([features])
            
            # Predict
            predicted_occupancy = float(occupancy_model.predict(features_scaled)[0])
            predicted_tickets = int(tickets_model.predict(features_scaled)[0])
            
            # Pricing recommendation
            if predicted_occupancy > 85:
                multiplier = 1.20
                action = "INCREASE"
            elif predicted_occupancy < 65:
                multiplier = 0.85
                action = "DECREASE"
            else:
                multiplier = 1.0
                action = "MAINTAIN"
            
            optimized_price = int(zone_info['base_price'] * multiplier)
            revenue = predicted_tickets * optimized_price
            
            total_predicted_tickets += predicted_tickets
            total_revenue += revenue
            
            results.append({
                'zone': zone_name,
                'capacity': zone_info['capacity'],
                'base_price': zone_info['base_price'],
                'predicted_occupancy': round(predicted_occupancy, 2),
                'predicted_tickets': predicted_tickets,
                'pricing_action': action,
                'optimized_price': optimized_price,
                'price_change': f"{((multiplier - 1) * 100):+.0f}%",
                'expected_revenue': revenue
            })
        
        # Sort by occupancy (highest first)
        results.sort(key=lambda x: x['predicted_occupancy'], reverse=True)
        
        return jsonify({
            'success': True,
            'match_info': {
                'match_type': match_data['Match_Type'],
                'teams': f"{match_data['Team_1']} vs {match_data['Team_2']}",
                'venue': match_data['Venue'],
                'is_weekend': bool(match_data['Is_Weekend']),
                'has_stars': bool(match_data['Has_Star_Players'])
            },
            'zones': results,
            'summary': {
                'total_capacity': 33000,
                'total_predicted_tickets': total_predicted_tickets,
                'overall_occupancy': round((total_predicted_tickets / 33000) * 100, 2),
                'total_expected_revenue': total_revenue
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/simulate', methods=['POST'])
def simulate_scenarios():
    """
    Simulate different pricing scenarios
    
    Expected JSON input:
    {
        "base_match": { ... match data ... },
        "scenarios": ["increase_all_20", "decrease_budget_zones", "balanced"]
    }
    """
    try:
        data = request.json
        match_data = data['base_match']
        
        # Default scenario: balanced pricing
        zones_config = {
            'Premium': {'capacity': 5000, 'base_price': 4000},
            'VIP': {'capacity': 2000, 'base_price': 7000},
            'Upper_Deck': {'capacity': 15000, 'base_price': 1500},
            'Lower_Deck': {'capacity': 10000, 'base_price': 2500},
            'Corporate_Box': {'capacity': 1000, 'base_price': 12000}
        }
        
        scenarios_results = {}
        
        # Scenario 1: Current prices (baseline)
        baseline = simulate_pricing(match_data, zones_config, 1.0)
        scenarios_results['baseline'] = baseline
        
        # Scenario 2: Increase all prices by 20%
        increased = simulate_pricing(match_data, zones_config, 1.20)
        scenarios_results['price_increase_20'] = increased
        
        # Scenario 3: Decrease all prices by 15%
        decreased = simulate_pricing(match_data, zones_config, 0.85)
        scenarios_results['price_decrease_15'] = decreased
        
        return jsonify({
            'success': True,
            'scenarios': scenarios_results
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

def simulate_pricing(match_data, zones_config, price_multiplier):
    """Helper function to simulate pricing scenario"""
    total_tickets = 0
    total_revenue = 0
    
    for zone_name, zone_info in zones_config.items():
        zone_data = match_data.copy()
        zone_data['Zone'] = zone_name
        zone_data['Zone_Capacity'] = zone_info['capacity']
        zone_data['Base_Price'] = int(zone_info['base_price'] * price_multiplier)
        
        zone_data = calculate_derived_features(zone_data)
        zone_data['Match_Type_encoded'] = encode_categorical(zone_data['Match_Type'], 'Match_Type')
        zone_data['Match_Format_encoded'] = encode_categorical(zone_data['Match_Format'], 'Match_Format')
        zone_data['Venue_encoded'] = encode_categorical(zone_data['Venue'], 'Venue')
        zone_data['Match_Importance_encoded'] = encode_categorical(zone_data['Match_Importance'], 'Match_Importance')
        zone_data['Zone_encoded'] = encode_categorical(zone_data['Zone'], 'Zone')
        
        features = [zone_data[col] for col in feature_cols]
        features_scaled = scaler.transform([features])
        
        predicted_tickets = int(tickets_model.predict(features_scaled)[0])
        revenue = predicted_tickets * zone_data['Base_Price']
        
        total_tickets += predicted_tickets
        total_revenue += revenue
    
    return {
        'total_tickets': total_tickets,
        'total_revenue': total_revenue,
        'occupancy': round((total_tickets / 33000) * 100, 2)
    }

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)