import pandas as pd
import numpy as np

class DataPreprocessor:
    def __init__(self):
        self.location_stats = None
        
    def load_data(self, filepath):
        """Load data from CSV"""
        data = pd.read_csv(filepath)
        return data
    
    def drop_unnecessary_columns(self, data):
        """Drop columns not needed for model"""
        columns_to_drop = ['availability', 'society', 'area_type', 'balcony']
        return data.drop(columns_to_drop, axis='columns')
    
    def remove_null_values(self, data):
        """Remove rows with null values"""
        return data.dropna()
    
    def add_bhk_column(self, data):
        """Extract BHK from size column"""
        data['BHK'] = data['size'].apply(lambda x: int(x.split(' ')[0]))
        return data
    
    def convert_total_sqft(self, data):
        """Convert total_sqft to float"""
        def convert(x):
            tokens = x.split('-')
            if len(tokens) == 2:
                return (float(tokens[0]) + float(tokens[1])) / 2
            try:
                return float(x)
            except:
                return None
        
        data['total_sqft'] = data['total_sqft'].apply(convert)
        return data.dropna()
    
    def add_price_per_sqft(self, data):
        """Calculate price per square foot"""
        data['price_per_sqft'] = data['price'] * 100000 / data['total_sqft']
        return data
    
    def remove_outliers_by_sqft(self, data):
        """Remove properties with unusually low sqft per BHK"""
        return data[(data.total_sqft / data.BHK) >= 300]
    
    def remove_price_outliers(self, data):
        """Remove price outliers using statistics"""
        df_out = pd.DataFrame()
        for key, subdf in data.groupby('location'):
            m = np.mean(subdf.price_per_sqft)
            st = np.std(subdf.price_per_sqft)
            reduced_df = subdf[(subdf.price_per_sqft > (m - st)) & 
                              (subdf.price_per_sqft <= (m + st))]
            df_out = pd.concat([df_out, reduced_df], ignore_index=True)
        return df_out
    
    def remove_bhk_outliers(self, data):
        """Remove BHK outliers based on price per sqft"""
        exclude_indices = np.array([])
        for location, location_df in data.groupby('location'):
            bhk_stats = {}
            for bhk, bhk_df in location_df.groupby('BHK'):
                bhk_stats[bhk] = {
                    'mean': np.mean(bhk_df.price_per_sqft),
                    'std': np.std(bhk_df.price_per_sqft),
                    'count': bhk_df.shape[0]
                }
            for bhk, bhk_df in location_df.groupby('BHK'):
                stats = bhk_stats.get(bhk - 1)
                if stats and stats['count'] > 5:
                    exclude_indices = np.append(
                        exclude_indices,
                        bhk_df[bhk_df.price_per_sqft < stats['mean']].index.values
                    )
        return data.drop(exclude_indices, axis='index')
    
    def remove_bath_outliers(self, data):
        """Remove properties with unrealistic bathroom counts"""
        return data[data.bath < data.BHK + 2]
    
    def consolidate_locations(self, data, threshold=10):
        """Group infrequent locations as 'other'"""
        data.location = data.location.apply(lambda x: x.strip())
        location_stats = data.groupby('location')['location'].agg('count').sort_values(ascending=False)
        location_stats_less_than_threshold = location_stats[location_stats <= threshold]
        data['location'] = data.location.apply(
            lambda x: 'other' if x in location_stats_less_than_threshold else x
        )
        return data
    
    def preprocess(self, filepath):
        """Complete preprocessing pipeline"""
        data = self.load_data(filepath)
        data = self.drop_unnecessary_columns(data)
        data = self.remove_null_values(data)
        data = self.add_bhk_column(data)
        data = self.convert_total_sqft(data)
        data = self.add_price_per_sqft(data)
        data = self.consolidate_locations(data)
        data = self.remove_outliers_by_sqft(data)
        data = self.remove_price_outliers(data)
        data = self.remove_bhk_outliers(data)
        data = self.remove_bath_outliers(data)
        
        # Drop temporary columns
        data = data.drop(['size', 'price_per_sqft'], axis='columns')
        
        return data