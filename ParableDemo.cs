/* ====================================================================
   Copyright 2024-2026 Marc Tolkmitt

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

using System;

namespace MatrixFFN
{
    /// <summary>
    /// The example of the demo program without any UI: the parable as dataset and
    /// a 'FFN' learning it. Every problem is an exception with a clear text,
    /// the window shows it.
    /// </summary>
    internal class ParableDemo
    {
        /// <summary>
        /// created on: 01.12.26
        /// last edit: 18.12.26
        /// </summary>
        public static readonly Version version = new( "0.2.0" );
        /// <summary>
        /// layers of the example network
        /// </summary>
        static readonly int[] topic = { 2, 40, 20, 10, 1 };
        /// <summary>
        /// the network, null before 'InitNetwork' or 'Load'
        /// </summary>
        FFN? network;

        /// <summary>
        /// input patterns: x twice, -10 to 10
        /// </summary>
        public double[][] Inputs { get; }
        /// <summary>
        /// output patterns: x * x
        /// </summary>
        public double[][] Outputs { get; }

        /// <summary>
        /// Constructor, creates the dataset.
        /// </summary>
        public ParableDemo( )
        {
            Inputs = new double[ 21 ][];
            Outputs = new double[ 21 ][];
            for ( int pos = 0; pos < 21; pos++ )
            {
                double x = pos - 10;
                Inputs[ pos ] = new double[] { x, x };
                Outputs[ pos ] = new double[] { x * x };

            }

        }   // end: ParableDemo ( constructor )

        /// <summary>
        /// Creates a new untrained network.
        /// </summary>
        /// <returns>description of the network</returns>
        public string InitNetwork( )
        {
            network = new FFN( ( int[] )topic.Clone( ), true );
            return ( network.ToString( ) );

        }   // end: InitNetwork

        /// <summary>
        /// Trains the network with the whole dataset.
        /// </summary>
        /// <param name="epochs">number of epochs</param>
        /// <returns>result text of 'Fit'</returns>
        public string Train( long epochs )
        {
            return ( GetNetwork( ).Fit( Inputs, Outputs, epochs ) );

        }   // end: Train

        /// <summary>
        /// Predicts the whole dataset.
        /// </summary>
        /// <returns>one line per pattern: input, wanted, predicted</returns>
        public double[][] Predict( )
        {
            FFN net = GetTrainedNetwork( );
            double[][] result = new double[ Inputs.Length ][];
            for ( int pos = 0; pos < Inputs.Length; pos++ )
            {
                double value = net.Predict( Inputs[ pos ] )[ 0 ];
                result[ pos ] = new double[]
                    { Inputs[ pos ][ 0 ], Outputs[ pos ][ 0 ], Math.Round( value, 2 ) };

            }
            return ( result );

        }   // end: Predict

        /// <summary>
        /// Saves the trained network.
        /// </summary>
        /// <param name="fileName">target file</param>
        public void Save( string fileName )
        {
            GetTrainedNetwork( ).SaveData( fileName );

        }   // end: Save

        /// <summary>
        /// Loads a network. The old one stays if the file is not fitting.
        /// </summary>
        /// <param name="fileName">source file</param>
        /// <returns>description of the network</returns>
        public string Load( string fileName )
        {
            // first reading only tells the layers
            int[] layers = new FFN( fileName ).layersTopic;
            if ( ( layers.Length < 3 ) || ( layers[ 0 ] != 2 ) || ( layers[ ^1 ] != 1 ) )
                throw new ArgumentException(
                    "the network does not fit to the parable ( 2 inputs, 1 output needed )" );
            // 'FFN( fileName )' alone can not be trained any further: create the full size, then load
            FFN loaded = new( layers, true, fileName );
            loaded.LoadData( fileName );
            loaded.fileName = fileName;
            network = loaded;
            return ( network.ToString( ) + $"epochs: {network.epochsNumber}" );

        }   // end: Load

        /// <summary>
        /// Delivers the network or says what is missing.
        /// </summary>
        /// <returns>the network</returns>
        FFN GetNetwork( )
        {
            return ( network ?? throw new InvalidOperationException(
                "no network: first 'Initialize the network' or 'Load ...'" ) );

        }   // end: GetNetwork

        /// <summary>
        /// Delivers the network if it has already learned.
        /// </summary>
        /// <returns>the network</returns>
        FFN GetTrainedNetwork( )
        {
            FFN net = GetNetwork( );
            if ( net.epochsNumber == 0 )
                throw new InvalidOperationException( "the network is untrained: first 'Train ...'" );
            return ( net );

        }   // end: GetTrainedNetwork

    }   // end: class ParableDemo

}   // end: namespace MatrixFFN
