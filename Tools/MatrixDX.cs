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
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// This class implements the matrix calculations for the
    /// neuronal net. Variant for DirectX ( Direct3D 12 compute shaders ).
    /// But these functions can be used completely freely.
    /// <para>
    /// Most important here is the multiplication of two matrices
    /// using the Falk-scheme.
    /// </para>
    /// <para>Like 'MatrixILGPU' it has a CPU-side ( 'data' ) and a GPU-side. The kernels
    /// ( 'MatrixDX.hlsl' ) are recorded and run together at the next synchronization:
    /// for the speed you have to synchronize the CPU-side to your convenience
    /// ( 'SynchronizeCPU' ) if you use these functions freely. Functions returning a new
    /// 'MatrixDX', 'Clone', 'ToString', 'ToArray', 'MS_Sum' and saving do it themselves.
    /// </para>
    /// <para>The results are bitwise those of 'Matrix', only the sigmoid uses the own
    /// 'ExpDouble' ( HLSL has no 'exp' for 'double' ): bitwise like 'ExpDouble' on the CPU,
    /// some ULP away from 'Math.Exp' ( measured 18.12.26 on WARP: at most 3 ULP for 4018 values
    /// in [ -40, 40 ] and the borders of 'ExpDouble' ).</para>
    /// <para>The device: a graphics card that calculates in 'double', else WARP
    /// ( 'deviceChoice', 'DeviceChoice_DX' ).</para>
    /// <para>The functions are done in three different ways:</para>
    /// <para>- operation on the internal 'MatrixDX'</para>
    /// <para>- static Matrix function: operation on returned 'MatrixDX'</para>
    /// <para>- static void function: operation on targeted 'MatrixDX' ( best speed ) </para>
    /// </summary>
    public class MatrixDX : IDisposable
    {
        /// <summary>
        /// created on: 18.12.26
        /// last edit: 26.12.26
        /// <para>0.3.0: sigmoid and derivative with the parameter 'temperature' ( default 1 ),
        /// handed to the shader as the value of the constants</para>
        /// </summary>
        public Version version = new("0.3.0");

        // -----------------------------------        the device ( like 'MatrixILGPU' )

        /// <summary>
        /// DirectX: one 'AcceleratorDX' shared by all instances without an own one
        /// </summary>
        internal static AcceleratorDX? sharedAccelerator;
        /// <summary>
        /// the choice of the device, see 'DeviceChoice_DX'
        /// </summary>
        static DeviceChoice_DX _deviceChoice = new DeviceChoice_DX( );
        /// <summary>
        /// The choice of the device for all DirectX classes ( graphics card, WARP ).
        /// Set it before the first 'MatrixDX', they share one 'AcceleratorDX'.
        /// </summary>
        /// <exception cref="InvalidOperationException">the 'AcceleratorDX' is already in use</exception>
        public static DeviceChoice_DX deviceChoice
        {
            get { return ( _deviceChoice ); }
            set
            {
                if ( sharedAccelerator != null )
                    throw new InvalidOperationException(
                        $"MatrixDX.deviceChoice: the device '{sharedAccelerator.Name}' is already in use, set the choice before the first 'MatrixDX'" );
                _deviceChoice = value;
            }

        }   // end: deviceChoice
        /// <summary>
        /// name of the chosen device, or "-" before the first 'MatrixDX'
        /// </summary>
        public static string deviceName
        {
            get { return ( sharedAccelerator == null ? "-" : sharedAccelerator.adapter.ToString( ) ); }

        }   // end: deviceName
        /// <summary>
        /// one 'AcceleratorDX' per adapter, created at the first use
        /// </summary>
        static readonly Dictionary<AdapterDX, AcceleratorDX> acceleratorsOfAdapters = new( );
        /// <summary>
        /// guards 'sharedAccelerator' and 'acceleratorsOfAdapters'
        /// </summary>
        static readonly object engineLock = new( );

        /// <summary>
        /// The 'AcceleratorDX' of a chosen device, for 'MatrixDX' objects on this device
        /// ( e.g. 'new MatrixDX( accelerator, 3, 3, 0 )' ). Every adapter gets one
        /// 'AcceleratorDX', created at the first call and kept until the program ends.
        /// </summary>
        /// <param name="choice">the choice of the device</param>
        /// <returns>the 'AcceleratorDX' of the device</returns>
        /// <exception cref="InvalidOperationException">the chosen device does not exist</exception>
        public static AcceleratorDX GetAccelerator( DeviceChoice_DX choice )
        {
            lock ( engineLock )
            {
                AdapterDX chosen = choice.ChooseAdapter( AcceleratorDX.Adapters( ) );
                if ( !acceleratorsOfAdapters.TryGetValue( chosen, out AcceleratorDX? found ) )
                {   // first use of this adapter
                    found = new AcceleratorDX( chosen );
                    acceleratorsOfAdapters[ chosen ] = found;

                }   // end: first use of this adapter
                return ( found );

            }

        }   // end: GetAccelerator

        /// <summary>
        /// The 'AcceleratorDX' of 'deviceChoice', used by every 'MatrixDX'
        /// created without an 'AcceleratorDX'.
        /// </summary>
        /// <returns>the 'AcceleratorDX' of 'deviceChoice'</returns>
        internal static AcceleratorDX DefaultAccelerator( )
        {
            lock ( engineLock )
            {
                sharedAccelerator ??= GetAccelerator( deviceChoice );
                return ( sharedAccelerator );

            }

        }   // end: DefaultAccelerator

        /// <summary>
        /// DirectX: the 'AcceleratorDX' this 'MatrixDX' is on
        /// </summary>
        public AcceleratorDX acceleratorUsed
        {
            get { return ( accelerator ); }

        }   // end: acceleratorUsed

        // -----------------------------------        the data

        /// <summary>
        /// data of the matrix ( CPU-side )
        /// </summary>
        public double[,] data;
        /// <summary>
        /// X-size of the matrix
        /// </summary>
        public int sizeX;
        /// <summary>
        /// Y-size of the matrix
        /// </summary>
        public int sizeY;
        /// <summary>
        /// filename for the own saving
        /// </summary>
        public string fileName = "MatrixDX";
        /// <summary>
        /// DirectX: the device of this 'MatrixDX'
        /// </summary>
        AcceleratorDX accelerator;
        /// <summary>
        /// DirectX: the GPU-side of 'data', same order as 'double[ , ]'
        /// </summary>
        BufferDX dataDx;
        /// <summary>
        /// DirectX: one element for 'MS_Sum', created at its first use
        /// </summary>
        BufferDX? sumDx;
        /// <summary>
        /// 'Dispose' was called: the GPU-side is freed
        /// </summary>
        bool isDisposed;

        // -----------------------------------        the constructors

        /// <summary>
        /// parameterless constructor
        /// </summary>
        public MatrixDX( ) : this( ( AcceleratorDX? )null )
        {

        }   // end: MatrixDX ( constructor )

        /// <summary>
        /// parameterless constructor on a chosen device
        /// </summary>
        /// <param name="onAccelerator">the device ( 'GetAccelerator' ), null: the one of 'deviceChoice'</param>
        public MatrixDX( AcceleratorDX? onAccelerator )
        {
            // minimal matrix [ 1 x 1 ]
            sizeX = 1;
            sizeY = 1;
            data = new double[ sizeX, sizeY ];
            accelerator = onAccelerator ?? DefaultAccelerator( );
            dataDx = accelerator.Allocate( sizeX * sizeY );

        }   // end: MatrixDX ( constructor )

        /// <summary>
        /// constructor, filling the 'MatrixDX' with random
        /// values between [ -1, 1 ].
        /// <para>You can use your own spans.</para>
        /// </summary>
        /// <param name="inX">X-size of the 'MatrixDX'</param>
        /// <param name="inY">Y-size of the 'MatrixDX'</param>
        /// <param name="min">lower threshold for the random numbers</param>
        /// <param name="max">upper threshold for the random numbers</param>
        public MatrixDX( int inX, int inY, double min = -1, double max = 1 ) : this( null, inX, inY, min, max )
        {

        }   // end: MatrixDX ( constructor )

        /// <summary>
        /// constructor on a chosen device, filling the 'MatrixDX' with random
        /// values between [ -1, 1 ].
        /// <para>You can use your own spans.</para>
        /// </summary>
        /// <param name="onAccelerator">the device ( 'GetAccelerator' ), null: the one of 'deviceChoice'</param>
        /// <param name="inX">X-size of the 'MatrixDX'</param>
        /// <param name="inY">Y-size of the 'MatrixDX'</param>
        /// <param name="min">lower threshold for the random numbers</param>
        /// <param name="max">upper threshold for the random numbers</param>
        public MatrixDX( AcceleratorDX? onAccelerator, int inX, int inY, double min = -1, double max = 1 )
        {
            // same check as in 'Matrix' ( Y-size 0 is used as placeholder, e.g. 'FFN( string name )' )
            if ( ( inX < 1 ) || ( inY < 0 ) )
                throw new ArgumentException(
                    $"MatrixDX: X-size must be at least 1, Y-size at least 0 ( given [ {inX}, {inY} ] ), Abort!",
                    "( (inX < 1) || (inY < 0) )" );
            Random zufall = new();

            sizeX = inX;
            sizeY = inY;
            data = new double[ sizeX, sizeY ];
            for ( int posX = 0; posX < sizeX; posX++ )
            {
                for ( int posY = 0; posY < sizeY; posY++ )
                {
                    data[ posX, posY ] =
                        min + ( zufall.NextDouble( ) * ( max - min ) );

                }

            }
            accelerator = onAccelerator ?? DefaultAccelerator( );
            dataDx = accelerator.Allocate( sizeX * sizeY );
            SynchronizeGPU( );

        }   // end: MatrixDX ( constructor )

        /// <summary>
        /// constructor setting a special value for all elements.
        /// <para>The fastest done is the zero-matrix.</para>
        /// </summary>
        /// <param name="inX">X-size of the 'MatrixDX'</param>
        /// <param name="inY">Y-size of the 'MatrixDX'</param>
        /// <param name="val">your element value</param>
        public MatrixDX( int inX, int inY, double val ) : this( null, inX, inY, val )
        {

        }   // end: MatrixDX ( constructor )

        /// <summary>
        /// constructor on a chosen device setting a special value for all elements.
        /// <para>The fastest done is the zero-matrix: the GPU-side starts with zeros.</para>
        /// </summary>
        /// <param name="onAccelerator">the device ( 'GetAccelerator' ), null: the one of 'deviceChoice'</param>
        /// <param name="inX">X-size of the 'MatrixDX'</param>
        /// <param name="inY">Y-size of the 'MatrixDX'</param>
        /// <param name="val">your element value</param>
        public MatrixDX( AcceleratorDX? onAccelerator, int inX, int inY, double val )
        {
            // same check as in 'Matrix' ( Y-size 0 is used as placeholder, e.g. 'FFN( string name )' )
            if ( ( inX < 1 ) || ( inY < 0 ) )
                throw new ArgumentException(
                    $"MatrixDX: X-size must be at least 1, Y-size at least 0 ( given [ {inX}, {inY} ] ), Abort!",
                    "( (inX < 1) || (inY < 0) )" );
            sizeX = inX;
            sizeY = inY;
            data = new double[ sizeX, sizeY ];
            accelerator = onAccelerator ?? DefaultAccelerator( );
            dataDx = accelerator.Allocate( sizeX * sizeY );
            // like 'Matrix': also -0.0 leaves the zeros ( +0.0 )
            if ( val == 0 )
                return;
            for ( int posX = 0; posX < sizeX; posX++ )
            {
                for ( int posY = 0; posY < sizeY; posY++ )
                {
                    data[ posX, posY ] = val;

                }

            }
            SynchronizeGPU( );

        }   // end: MatrixDX ( constructor )

        /// <summary>
        /// copy constructor: a new 'MatrixDX' with its own data
        /// on the CPU and on the GPU, the source stays untouched.
        /// </summary>
        /// <param name="source">'MatrixDX' to copy</param>
        public MatrixDX( MatrixDX source )
        {
            CheckDisposed( source );
            source.SynchronizeCPU( );
            sizeX = source.sizeX;
            sizeY = source.sizeY;
            data = ( double[ , ] )source.data.Clone( );
            fileName = source.fileName;
            accelerator = source.accelerator;
            dataDx = accelerator.Allocate( sizeX * sizeY );
            SynchronizeGPU( );

        }   // end: MatrixDX ( constructor )

        /// <summary>
        /// This constructor loads his data from a BinaryReader
        /// and initializes himself with them.
        /// </summary>
        /// <param name="reader">a 'BinaryReader'</param>
        public MatrixDX( BinaryReader reader ) : this( null, reader )
        {

        }   // end: MatrixDX ( constructor )

        /// <summary>
        /// This constructor on a chosen device loads his data from a BinaryReader
        /// and initializes himself with them.
        /// </summary>
        /// <param name="onAccelerator">the device ( 'GetAccelerator' ), null: the one of 'deviceChoice'</param>
        /// <param name="reader">a 'BinaryReader'</param>
        public MatrixDX( AcceleratorDX? onAccelerator, BinaryReader reader ) : this( onAccelerator )
        {
            LoadDataFromReader( reader );

        }   // end: MatrixDX ( constructor )

        // -------------------------------------        output functions

        /// <summary>
        /// Delivers a copy of the 'MatrixDX' with its own data
        /// on the CPU and on the GPU ( deep copy ).
        /// </summary>
        /// <returns>the new 'MatrixDX'</returns>
        public MatrixDX Clone( )
        {
            return ( new MatrixDX( this ) );

        }   // end: Clone

        /// <summary>
        /// standard output of the 'MatrixDX' ( synchronizes the CPU-side first ).
        /// </summary>
        /// <returns>string representation of the 'MatrixDX'</returns>
        override
        public string ToString( )
        {
            SynchronizeCPU( );
            string meldung = $"Output of the 'MatrixDX' [ {sizeX}, {sizeY} ]\n";
            string text;
            for ( int posY = 0; posY < sizeY; posY++ )
            {
                text = "[ ";
                for ( int posX = 0; posX < sizeX; posX++ )
                    text += data[ posX, posY ] + " ";
                text += "]\n";
                meldung += text;

            }
            meldung += "--------------------------------------------------\n";
            return ( meldung );

        }   // end: ToString

        /// <summary>
        /// Gives the 'MatrixDX' via ToString() to standard output.
        /// </summary>
        public void Print( )
        {
            System.Console.WriteLine( ToString( ) );

        }   // end: Print

        // --------------------------------------------     the ADDS

        /// <summary>
        /// Add the 'value' to each element
        /// of the internal 'MatrixDX'.
        /// </summary>
        /// <param name="value">value to add</param>
        public void AddScalar( double value )
        {
            CheckDisposed( this );
            Flat( "AddScalar", this, null, this, value );

        }   // end: AddScalar

        /// <summary>
        /// Add the 'value' to each element
        /// of the internal 'MatrixDX'.
        /// </summary>
        /// <param name="matrix">source</param>
        /// <param name="value">value to add</param>
        /// <returns>result 'MatrixDX'</returns>
        public static MatrixDX AddScalar( MatrixDX matrix, double value )
        {
            CheckDisposed( matrix );
            MatrixDX temp = new( matrix.accelerator, matrix.sizeX, matrix.sizeY, 0 );
            Flat( "AddScalar", matrix, null, temp, value );
            temp.SynchronizeCPU( );

            return ( temp );

        }   // end: AddScalar

        /// <summary>
        /// Add the 'value' to each element
        /// of the internal 'MatrixDX' and delivers the result
        /// to the target 'MatrixDX' ( best speed ).
        /// </summary>
        /// <param name="source">source</param>
        /// <param name="value">value to add</param>
        /// <param name="target">reference to the target</param>
        public static void AddScalar_Target( MatrixDX source, double value, MatrixDX target )
        {
            CheckDisposed( source, target );
            if ( ( source.sizeX != target.sizeX )
                    || ( source.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.AddScalar_Target: different sizes of the matrices, Abort!",
                    "( ( source.sizeX != target.sizeX )\r\n" +
                    "|| ( source.sizeY != target.sizeY ) )" );
            Flat( "AddScalar", source, null, target, value );

        }   // end: AddScalar_Target

        /// <summary>
        /// Adds a same sized 'MatrixDX' to the internal.
        /// </summary>
        /// <param name="m">that to add one</param>
        public void AddMatrix( MatrixDX m )
        {
            CheckDisposed( this, m );
            if ( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.AddMatrix: different sizes of the matrices, Abort!",
                    "( (sizeX != m.sizeX) || (sizeY != m.sizeY) )" );
            Flat( "AddMatrix", this, m, this, 0 );

        }   // end: AddMatrix

        /// <summary>
        /// Adds two same sized 'MatrixDX's.
        /// </summary>
        /// <param name="m1">'MatrixDX' 1</param>
        /// <param name="m2">'MatrixDX' 2</param>
        /// <returns>resulting 'MatrixDX'</returns>
        public static MatrixDX AddMatrix( MatrixDX m1, MatrixDX m2 )
        {
            CheckDisposed( m1, m2 );
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.AddMatrix: different sizes of the matrices, Abort!",
                    "( (m1.sizeX != m2.sizeX) || (m1.sizeY != m2.sizeY) )" );
            MatrixDX temp = new( m1.accelerator, m1.sizeX, m1.sizeY, 0 );
            Flat( "AddMatrix", m1, m2, temp, 0 );
            temp.SynchronizeCPU( );

            return ( temp );

        }   // end: AddMatrix

        /// <summary>
        /// Adds two same sized 'MatrixDX's.
        /// </summary>
        /// <param name="m1">'MatrixDX' 1</param>
        /// <param name="m2">'MatrixDX' 2</param>
        /// <param name="target">target 'MatrixDX'</param>
        public static void AddMatrix( MatrixDX m1, MatrixDX m2, MatrixDX target )
        {
            CheckDisposed( m1, m2, target );
            bool weiter = true;
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                weiter = false;
            if ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )
                weiter = false;
            if ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )
                weiter = false;
            if ( !weiter )
                throw new ArgumentException(
                    "MatrixDX.AddMatrix: different sizes of the matrices, Abort!",
                    "((m1.sizeX != m2.sizeX) || (m1.sizeY != m2.sizeY))\r\n" +
                    "|| ((m1.sizeX != target.sizeX) || (m1.sizeY != target.sizeY))\r\n" +
                    "|| ((target.sizeX != m2.sizeX) || (target.sizeY != m2.sizeY))" );
            Flat( "AddMatrix", m1, m2, target, 0 );

        }   // end: AddMatrix

        // ------------------------------------------------        the SUBTRACTS

        /// <summary>
        /// Subtracts the 'value' from each element
        /// of the internal 'MatrixDX'.
        /// </summary>
        /// <param name="value">value to subtract</param>
        public void SubtractScalar( double value )
        {
            CheckDisposed( this );
            Flat( "SubtractScalar", this, null, this, value );

        }   // end: SubtractScalar

        /// <summary>
        /// Subtracts the 'value' from each element
        /// of the source 'MatrixDX'.
        /// </summary>
        /// <param name="matrix">source</param>
        /// <param name="value">value to subtract</param>
        /// <returns>result 'MatrixDX'</returns>
        public static MatrixDX SubtractScalar( MatrixDX matrix, double value )
        {
            CheckDisposed( matrix );
            MatrixDX temp = new( matrix.accelerator, matrix.sizeX, matrix.sizeY, 0 );
            Flat( "SubtractScalar", matrix, null, temp, value );
            temp.SynchronizeCPU( );

            return ( temp );

        }   // end: SubtractScalar

        /// <summary>
        /// Subtracts the 'value' from each element
        /// of the internal 'MatrixDX' and
        /// delivers the target ( best speed ).
        /// </summary>
        /// <param name="source">source 'MatrixDX'</param>
        /// <param name="value">value to subtract</param>
        /// <param name="target">target 'MatrixDX'</param>
        public static void SubtractScalar_Target( MatrixDX source, double value, MatrixDX target )
        {
            CheckDisposed( source, target );
            if ( ( source.sizeX != target.sizeX )
                    || ( source.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.SubtractScalar_Target: different sizes of the matrices, Abort!",
                    "( ( source.sizeX != target.sizeX )\r\n" +
                    "|| ( source.sizeY != target.sizeY ) )" );
            Flat( "SubtractScalar", source, null, target, value );

        }   // end: SubtractScalar_Target

        /// <summary>
        /// Subtracts a even sized 'MatrixDX' from the internal one.
        /// </summary>
        /// <param name="m">the to subtract 'MatrixDX'</param>
        public void SubtractMatrix( MatrixDX m )
        {
            CheckDisposed( this, m );
            if ( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.SubtractMatrix: different sizes of the matrices, Abort!",
                    "( (sizeX != m.sizeX) || (sizeY != m.sizeY) )" );
            Flat( "SubtractMatrix", this, m, this, 0 );

        }   // end: SubtractMatrix

        /// <summary>
        /// Subtraction of two 'MatrixDX's.
        /// </summary>
        /// <param name="m1">'MatrixDX' 1</param>
        /// <param name="m2">'MatrixDX' 2</param>
        /// <returns>result 'MatrixDX'</returns>
        public static MatrixDX SubtractMatrix( MatrixDX m1, MatrixDX m2 )
        {
            CheckDisposed( m1, m2 );
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.SubtractMatrix: different sizes of the matrices, Abort!",
                    "( (m1.sizeX != m2.sizeX) || (m1.sizeY != m2.sizeY) )" );
            MatrixDX temp = new( m1.accelerator, m1.sizeX, m1.sizeY, 0 );
            Flat( "SubtractMatrix", m1, m2, temp, 0 );
            temp.SynchronizeCPU( );

            return ( temp );

        }   // end: SubtractMatrix

        /// <summary>
        /// Subtraction of two 'MatrixDX's.
        /// </summary>
        /// <param name="m1">'MatrixDX' 1</param>
        /// <param name="m2">'MatrixDX' 2</param>
        /// <param name="target">target 'MatrixDX'</param>
        public static void SubtractMatrix( MatrixDX m1, MatrixDX m2, MatrixDX target )
        {
            CheckDisposed( m1, m2, target );
            bool weiter = true;
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                weiter = false;
            if ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )
                weiter = false;
            if ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )
                weiter = false;
            if ( !weiter )
                throw new ArgumentException(
                    "MatrixDX.SubtractMatrix: different sizes of the matrices, Abort!",
                    "( (m1.sizeX != m2.sizeX) || (m1.sizeY != m2.sizeY))\r\n" +
                    "|| ((m1.sizeX != target.sizeX) || (m1.sizeY != target.sizeY))\r\n" +
                    "|| ((target.sizeX != m2.sizeX) || (target.sizeY != m2.sizeY))" );
            Flat( "SubtractMatrix", m1, m2, target, 0 );

        }   // end: SubtractMatrix

        // -------------------------------------------------       the TRANSPOSES

        /// <summary>
        /// Transposes the 'MatrixDX'.
        /// </summary>
        /// <param name="m">input 'MatrixDX'</param>
        /// <returns>result 'MatrixDX' [ m.sizeY, m.sizeX ]</returns>
        public static MatrixDX Transpose( MatrixDX m )
        {
            CheckDisposed( m );
            MatrixDX temp = new( m.accelerator, m.sizeY, m.sizeX, 0 );
            TransposeKernel( m, temp );
            temp.SynchronizeCPU( );

            return ( temp );

        }   // end: Transpose

        /// <summary>
        /// Transposes the 'MatrixDX'.
        /// </summary>
        /// <param name="source">source 'MatrixDX'</param>
        /// <param name="target">target 'MatrixDX' [ m.sizeY, m.sizeX ]</param>
        public static void Transpose( MatrixDX source, MatrixDX target )
        {
            CheckDisposed( source, target );
            if ( ( source.sizeX != target.sizeY )
                || ( source.sizeY != target.sizeX ) )
                throw new ArgumentException(
                    "MatrixDX.Transpose: incompatible sizes of the two matrices, Abort!",
                    "( (source.sizeX != target.sizeY)\r\n" +
                    "|| (source.sizeY != target.sizeX) )" );
            // the target would overwrite values that are still needed
            if ( ReferenceEquals( target, source ) )
                throw new ArgumentException(
                    "MatrixDX.Transpose: the target must not be the source, Abort!",
                    "( ReferenceEquals(target, source) )" );
            TransposeKernel( source, target );

        }   // end: Transpose

        /// <summary>
        /// DirectX: records the kernel 'Transpose' ( sizes of the source )
        /// </summary>
        static void TransposeKernel( MatrixDX source, MatrixDX target )
        {
            int count = source.sizeX * source.sizeY;
            ( uint groupsX, uint groupsY ) = AcceleratorDX.FlatGroups( count );
            source.accelerator.Dispatch( "Transpose", ( uint )count, ( uint )source.sizeX, ( uint )source.sizeY, 0, 0,
                source.dataDx, null, target.dataDx, groupsX, groupsY );

        }   // end: TransposeKernel

        // ------------------------------------------------------    die MULTIPLYS

        /// <summary>
        /// Multiplies every matrix element with a value.
        /// </summary>
        /// <param name="value">the multiplication's value</param>
        public void MultiplyScalar( double value )
        {
            CheckDisposed( this );
            Flat( "MultiplyScalar", this, null, this, value );

        }   // end: MultiplyScalar

        /// <summary>
        /// Multiplies every matrix element with a value.
        /// </summary>
        /// <param name="source">source 'MatrixDX'</param>
        /// <param name="value">the multiplication's value</param>
        /// <returns>result 'MatrixDX'</returns>
        public static MatrixDX MultiplyScalar( MatrixDX source, double value )
        {
            CheckDisposed( source );
            MatrixDX target = new( source.accelerator, source.sizeX, source.sizeY, 0 );
            Flat( "MultiplyScalar", source, null, target, value );
            target.SynchronizeCPU( );

            return ( target );

        }   // end: MultiplyScalar

        /// <summary>
        /// Multiplies every matrix element with a value and
        /// delivers it into the target'MatrixDX' ( best speed ).
        /// </summary>
        /// <param name="source">source 'MatrixDX'</param>
        /// <param name="value">the multiplication's value</param>
        /// <param name="target">target 'MatrixDX'</param>
        public static void MultiplyScalar( MatrixDX source, double value,
            MatrixDX target )
        {
            CheckDisposed( source, target );
            if ( ( source.sizeX != target.sizeX )
                || ( source.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.MultiplyScalar: incompatible sizes of the two matrices, Abort!",
                    "( (source.sizeX != target.sizeX)\r\n" +
                    "|| (source.sizeY != target.sizeY) )" );
            Flat( "MultiplyScalar", source, null, target, value );

        }   // end: MultiplyScalar

        /// <summary>
        /// Multiplies the input 'MatrixDX' to the internal if
        /// they have the same size.
        /// </summary>
        /// <param name="m">input 'MatrixDX'</param>
        public void MultiplySameSize( MatrixDX m )
        {
            CheckDisposed( this, m );
            if ( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.MultiplySameSize: incompatible sizes of the two matrices, Abort!",
                    "( (sizeX != m.sizeX) || (sizeY != m.sizeY) )" );
            Flat( "MultiplySameSize", this, m, this, 0 );

        }   // end: MultiplySameSize

        /// <summary>
        /// Multiplies the input 'MatrixDX' to the internal if
        /// they have the same size.
        /// </summary>
        /// <param name="m1">'MatrixDX' 1</param>
        /// <param name="m2">'MatrixDX' 2</param>
        /// <returns>result 'MatrixDX'</returns>
        public static MatrixDX MultiplySameSize( MatrixDX m1, MatrixDX m2 )
        {
            CheckDisposed( m1, m2 );
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.MultiplySameSize: incompatible sizes of the two matrices, Abort!",
                    "( (m1.sizeX != m2.sizeX) || (m1.sizeY != m2.sizeY) )" );
            MatrixDX target = new( m1.accelerator, m1.sizeX, m1.sizeY, 0 );
            Flat( "MultiplySameSize", m1, m2, target, 0 );
            target.SynchronizeCPU( );

            return ( target );

        }   // end: MultiplySameSize

        /// <summary>
        /// Multiplies the input 'MatrixDX' to the internal if
        /// they have the same size. result will be written
        /// into the target 'MatrixDX' ( best speed ).
        /// </summary>
        /// <param name="m1">'MatrixDX' 1</param>
        /// <param name="m2">'MatrixDX' 2</param>
        /// <param name="target">target 'MatrixDX'</param>
        public static void MultiplySameSize( MatrixDX m1, MatrixDX m2,
                MatrixDX target )
        {
            CheckDisposed( m1, m2, target );
            bool weiter = true;
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                weiter = false;
            if ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )
                weiter = false;
            if ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )
                weiter = false;
            if ( !weiter )
                throw new ArgumentException(
                    "MatrixDX.MultiplySameSize: incompatible sizes of the three matrices, Abort!",
                    "( (m1.sizeX != m2.sizeX) || (m1.sizeY != m2.sizeY) )\r\n" +
                    "|| ( (m1.sizeX != target.sizeX) || (m1.sizeY != target.sizeY) )\r\n" +
                    "|| ( (target.sizeX != m2.sizeX) || (target.sizeY != m2.sizeY) )" );
            Flat( "MultiplySameSize", m1, m2, target, 0 );

        }   // end: MultiplySameSize

        /// <summary>
        /// the heart piece: the 'crossproduct' using the Falk-scheme on both 'MatrixDX's.
        /// <para>
        /// Info: ( m1.sizeX == m2.sizeY ) 'AND' target[ m2.sizeX, m1.sizeY ]
        /// </para>
        /// </summary>
        /// <param name="m1">'MatrixDX' 1</param>
        /// <param name="m2">'MatrixDX' 2</param>
        /// <returns>result 'MatrixDX'</returns>
        public static MatrixDX Multiply( MatrixDX m1, MatrixDX m2 )
        {
            CheckDisposed( m1, m2 );
            if ( m1.sizeX != m2.sizeY )
                throw new ArgumentException(
                    "MatrixDX.Multiply: relational side of both 'MatrixDX's must be the same, Abort!",
                        "(m1.sizeX != m2.sizeY)" );
            MatrixDX target = new( m1.accelerator, m2.sizeX, m1.sizeY, 0 );
            MultiplyKernel( m1, m2, target );
            target.SynchronizeCPU( );

            return ( target );

        }   // end: Multiply

        /// <summary>
        /// the heart piece: the 'crossproduct' using the Falk-scheme on both 'MatrixDX's.
        /// Delivers to a target 'MatrixDX' ( best speed ).
        /// <para>
        /// Info: ( m1.sizeX == m2.sizeY ) 'AND' target[ m2.sizeX, m1.sizeY ]
        /// </para>
        /// </summary>
        /// <param name="m1">'MatrixDX' 1</param>
        /// <param name="m2">'MatrixDX' 2</param>
        /// <param name="target">result 'MatrixDX'</param>
        public static void Multiply( MatrixDX m1, MatrixDX m2,
                MatrixDX target )
        {
            CheckDisposed( m1, m2, target );
            bool weiter = true;
            if ( m1.sizeX != m2.sizeY )
                weiter = false;
            if ( target.sizeX != m2.sizeX )
                weiter = false;
            if ( target.sizeY != m1.sizeY )
                weiter = false;
            if ( !weiter )
                throw new ArgumentException(
                    "MatrixDX.Multiply: relational side of the three 'MatrixDX's must be the same, Abort!",
                    "(m1.sizeX != m2.sizeY)\r\n" +
                    "|| (target.sizeX != m2.sizeX)\r\n" +
                    "|| (target.sizeY != m1.sizeY)" );
            // the target would overwrite values that are still needed
            if ( ReferenceEquals( target, m1 ) || ReferenceEquals( target, m2 ) )
                throw new ArgumentException(
                    "MatrixDX.Multiply: the target must not be one of the inputs, Abort!",
                    "( ReferenceEquals(target, m1) || ReferenceEquals(target, m2) )" );
            MultiplyKernel( m1, m2, target );

        }   // end: Multiply

        /// <summary>
        /// DirectX: records the kernel 'Multiply', flat over the elements of the target
        /// like the other kernels ( no limit of 65535 groups per side )
        /// </summary>
        static void MultiplyKernel( MatrixDX m1, MatrixDX m2, MatrixDX target )
        {
            int count = target.sizeX * target.sizeY;
            ( uint groupsX, uint groupsY ) = AcceleratorDX.FlatGroups( count );
            m1.accelerator.Dispatch( "Multiply", ( uint )count, ( uint )target.sizeX, ( uint )target.sizeY, ( uint )m1.sizeX, 0,
                m1.dataDx, m2.dataDx, target.dataDx, groupsX, groupsY );

        }   // end: MultiplyKernel

        // ----------------------------------------------       the SIGMOIDS

        /// <summary>
        /// Activation function is the unsymmetrical logistic function -
        /// the internal 'MatrixDX' will be altered.
        /// <para>With 'temperature' the input is divided before: 1 / ( 1 + e^( -x / T ) ),
        /// handed to the shader as the value of the constants ( 'WertLo', 'WertHi' ).
        /// T = 1 is the classic sigmoid ( default ), a smaller T makes it steeper.</para>
        /// </summary>
        /// <param name="temperature">temperature T of the sigmoid, greater than 0 ( default 1 )</param>
        public void ToSigmoid( double temperature = 1.0 )
        {
            CheckDisposed( this );
            Flat( "ToSigmoid", this, null, this, temperature );

        }   // end: ToSigmoid

        /// <summary>
        /// Activation function is the unsymmetrical logistic function -
        /// returns the result 'MatrixDX'.
        /// <para>With 'temperature' like in 'ToSigmoid( )': 1 / ( 1 + e^( -x / T ) ).</para>
        /// </summary>
        /// <param name="source">input 'MatrixDX'</param>
        /// <param name="temperature">temperature T of the sigmoid, greater than 0 ( default 1 )</param>
        /// <returns>the sigmoid result 'MatrixDX'</returns>
        public static MatrixDX ToSigmoid( MatrixDX source, double temperature = 1.0 )
        {
            CheckDisposed( source );
            MatrixDX target = new( source.accelerator, source.sizeX, source.sizeY, 0 );
            Flat( "ToSigmoid", source, null, target, temperature );
            target.SynchronizeCPU( );

            return ( target );

        }   // end: ToSigmoid

        /// <summary>
        /// Activation function is the unsymmetrical logistic function -
        /// returns the result 'MatrixDX' into target ( best speed ).
        /// <para>With 'temperature' like in 'ToSigmoid( )': 1 / ( 1 + e^( -x / T ) ).</para>
        /// </summary>
        /// <param name="source">input 'MatrixDX'</param>
        /// <param name="target">the sigmoid result 'MatrixDX'</param>
        /// <param name="temperature">temperature T of the sigmoid, greater than 0 ( default 1 )</param>
        public static void ToSigmoid( MatrixDX source, MatrixDX target, double temperature = 1.0 )
        {
            CheckDisposed( source, target );
            if ( ( source.sizeX != target.sizeX )
                || ( source.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.ToSigmoid: incompatible sizes of the two matrices, Abort!",
                    "( (source.sizeX != target.sizeX)\r\n" +
                    "|| (source.sizeY != target.sizeY) )" );
            Flat( "ToSigmoid", source, null, target, temperature );

        }   // end: ToSigmoid

        // ----------------------------------------------       the DERIVES

        /// <summary>
        /// Derives the internal 'MatrixDX'. Makes only sense after 'ToSigmoid'.
        /// <para>With 'temperature' the same T as in 'ToSigmoid': s * ( 1 - s ) / T.</para>
        /// </summary>
        /// <param name="temperature">temperature T of the sigmoid, greater than 0 ( default 1 )</param>
        /// <returns>sigmoid derived 'MatrixDX'</returns>
        public MatrixDX DeriveSigmoid( double temperature = 1.0 )
        {
            CheckDisposed( this );
            MatrixDX temp = new( accelerator, sizeX, sizeY, 0 );
            Flat( "DeriveSigmoid", this, null, temp, temperature );
            temp.SynchronizeCPU( );

            return ( temp );

        }   // end: DeriveSigmoid

        /// <summary>
        /// Derives the given 'MatrixDX'. Makes only sense after 'ToSigmoid'.
        /// <para>With 'temperature' the same T as in 'ToSigmoid': s * ( 1 - s ) / T.</para>
        /// </summary>
        /// <param name="sigMatrix">input 'MatrixDX'</param>
        /// <param name="temperature">temperature T of the sigmoid, greater than 0 ( default 1 )</param>
        /// <returns>sigmoid derived 'MatrixDX'</returns>
        public static MatrixDX DeriveSigmoid( MatrixDX sigMatrix, double temperature = 1.0 )
        {
            return ( sigMatrix.DeriveSigmoid( temperature ) );

        }   // end: DeriveSigmoid

        /// <summary>
        /// Derives the given 'MatrixDX'. Makes only sense after 'ToSigmoid'.
        /// Delivers into target 'MatrixDX' ( best speed ).
        /// <para>With 'temperature' the same T as in 'ToSigmoid': s * ( 1 - s ) / T.</para>
        /// </summary>
        /// <param name="sigMatrix">input 'MatrixDX'</param>
        /// <param name="target">sigmoid derived 'MatrixDX'</param>
        /// <param name="temperature">temperature T of the sigmoid, greater than 0 ( default 1 )</param>
        public static void DeriveSigmoid( MatrixDX sigMatrix, MatrixDX target, double temperature = 1.0 )
        {
            CheckDisposed( sigMatrix, target );
            if ( ( sigMatrix.sizeX != target.sizeX )
                || ( sigMatrix.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixDX.DeriveSigmoid: incompatible sizes of the two matrices, Abort!",
                    "( (sigMatrix.sizeX != target.sizeX)\r\n" +
                    "|| (sigMatrix.sizeY != target.sizeY) )" );
            Flat( "DeriveSigmoid", sigMatrix, null, target, temperature );

        }   // end: DeriveSigmoid

        // ----------------------------------------------       MS_SUM

        /// <summary>
        /// Root out of the elemental's sum ( mean square sum )
        /// for the error calculation.
        /// <para>One thread on the GPU sums the squares in the order of 'Matrix'
        /// ( bitwise the same ), the root is taken on the CPU.</para>
        /// </summary>
        /// <returns>the absolute value of the error</returns>
        public double MS_Sum( )
        {
            CheckDisposed( this );
            int count = sizeX * sizeY;
            sumDx ??= accelerator.Allocate( 1 );
            double[ ] sum = new double[ 1 ];
            if ( count > 0 )
            {   // one thread, one group; no elements: the sum stays 0
                accelerator.Dispatch( "MeanSquare", ( uint )count, 0, 0, 0, 0, dataDx, null, sumDx, 1, 1 );
                accelerator.Download( sumDx, sum );

            }   // end: one thread, one group

            double sqrtSum = Math.Sqrt( sum[ 0 ] );
            return ( sqrtSum );

        }   // end: MS_Sum

        /// <summary>
        /// Root out of the elemental's sum ( mean square sum )
        /// for the error calculation.
        /// </summary>
        /// <param name="matrix">source 'MatrixDX'</param>
        /// <returns>the absolute value of the error</returns>
        public static double MS_Sum( MatrixDX matrix )
        {
            return ( matrix.MS_Sum( ) );

        }   // end: MS_Sum

        /// <summary>
        /// Root out of the elemental's sum ( mean square sum )
        /// for the error calculation.
        /// Delivered to the target ( best speed ).
        /// </summary>
        /// <param name="matrix">source 'MatrixDX'</param>
        /// <param name="sum">the result</param>
        public static void MS_Sum( MatrixDX matrix, out double sum )
        {
            sum = matrix.MS_Sum( );

        }   // end: MS_Sum

        // ---------------------------------------      Synchronize's

        /// <summary>
        /// For the speed you have to synchronize manually: runs all recorded
        /// kernels and copies the GPU-side into 'data'.
        /// </summary>
        public void SynchronizeCPU( )
        {
            CheckDisposed( this );
            accelerator.Download( dataDx, Elements( data ) );

        }   // end: SynchronizeCPU

        /// <summary>
        /// For the speed you have to synchronize manually: runs all recorded
        /// kernels and copies the GPU-side into 'data'.
        /// </summary>
        /// <param name="matrix">data to be treated</param>
        public static void SynchronizeCPU( MatrixDX matrix )
        {
            matrix.SynchronizeCPU( );

        }   // end: SynchronizeCPU

        /// <summary>
        /// For the speed you have to synchronize manually: copies 'data'
        /// to the GPU-side ( recorded, in order with the kernels ).
        /// </summary>
        public void SynchronizeGPU( )
        {
            CheckDisposed( this );
            accelerator.Upload( dataDx, Elements( data ) );

        }   // end: SynchronizeGPU

        /// <summary>
        /// For the speed you have to synchronize manually: copies 'data'
        /// to the GPU-side ( recorded, in order with the kernels ).
        /// </summary>
        /// <param name="matrix">data to be treated</param>
        public static void SynchronizeGPU( MatrixDX matrix )
        {
            matrix.SynchronizeGPU( );

        }   // end: SynchronizeGPU

        // ---------------------------------------      input/output helpers

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// This function produces a [ doubles.Length, 1 ]-'MatrixDX'
        /// </para>
        /// </summary>
        /// <param name="doubles">input field</param>
        /// <param name="onAccelerator">the device ( 'GetAccelerator' ), null: the one of 'deviceChoice'</param>
        /// <returns>the new 'MatrixDX'</returns>
        public static MatrixDX FromArray( double[ ] doubles, AcceleratorDX? onAccelerator = null )
        {
            MatrixDX temp = new( onAccelerator, doubles.Length, 1, 0 );
            for ( int pos = 0; pos < doubles.Length; pos++ )
                temp.data[ pos, 0 ] = doubles[ pos ];
            temp.SynchronizeGPU( );

            return ( temp );

        }   // end: FromArray

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// This function targets a [ doubles.Length, 1 ]-'MatrixDX'
        /// </para>
        /// </summary>
        /// <param name="doubles">input field</param>
        /// <param name="target">target 'MatrixDX'</param>
        public static void FromArray( double[ ] doubles, MatrixDX target )
        {
            // a target with Y-size 0 has no column to write into ( 24.12.26 )
            if ( ( doubles.Length != target.sizeX ) || ( target.sizeY < 1 ) )
                throw new ArgumentException(
                    "MatrixDX:FromArray -> incompatible size of the target matrix, Abort!",
                    "( ( doubles.Length != target.sizeX ) || ( target.sizeY < 1 ) )" );

            // get the newest values from the GPU first, the other columns are written back
            target.SynchronizeCPU( );
            for ( int pos = 0; pos < doubles.Length; pos++ )
                target.data[ pos, 0 ] = doubles[ pos ];
            target.SynchronizeGPU( );

        }   // end: FromArray

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// This function produces a [ 1, doubles.Length ]-Transpose-'MatrixDX'
        /// </para>
        /// </summary>
        /// <param name="doubles">input field</param>
        /// <param name="onAccelerator">the device ( 'GetAccelerator' ), null: the one of 'deviceChoice'</param>
        /// <returns>the new 'MatrixDX'</returns>
        public static MatrixDX FromArrayTranspose( double[ ] doubles, AcceleratorDX? onAccelerator = null )
        {
            MatrixDX temp = new( onAccelerator, 1, doubles.Length, 0 );
            for ( int pos = 0; pos < doubles.Length; pos++ )
                temp.data[ 0, pos ] = doubles[ pos ];
            temp.SynchronizeGPU( );

            return ( temp );

        }   // end: FromArrayTranspose

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// This function targets a [ 1, doubles.Length ]-Transpose-'MatrixDX'
        /// </para>
        /// </summary>
        /// <param name="doubles">input field</param>
        /// <param name="target">the target 'MatrixDX'</param>
        public static void FromArrayTranspose( double[ ] doubles, MatrixDX target )
        {
            if ( doubles.Length != target.sizeY )
                throw new ArgumentException(
                    "MatrixDX:FromArrayTranspose -> incompatible size of the target matrix, Abort!",
                    "( doubles.Length != target.sizeY )" );

            // get the newest values from the GPU first, the other rows are written back
            target.SynchronizeCPU( );
            for ( int pos = 0; pos < doubles.Length; pos++ )
                target.data[ 0, pos ] = doubles[ pos ];
            target.SynchronizeGPU( );

        }   // end: FromArrayTranspose

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// Writes the data of the internal 'MatrixDX' into a field.
        /// </para>
        /// </summary>
        /// <returns>result field</returns>
        public double[ ] ToArray( )
        {
            double[ ] temp = new double[ sizeX * sizeY ];
            ToArray( this, temp );

            return ( temp );

        }   // end: ToArray

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// Writes the data of the given 'MatrixDX' into a field.
        /// </para>
        /// </summary>
        /// <param name="matrix">source 'MatrixDX'</param>
        /// <returns>result field</returns>
        public static double[ ] ToArray( MatrixDX matrix )
        {
            return ( matrix.ToArray( ) );

        }   // end: ToArray

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// Writes the data of the given 'MatrixDX' into a target field.
        /// </para>
        /// </summary>
        /// <param name="matrix">source 'MatrixDX'</param>
        /// <param name="target">target field</param>
        public static void ToArray( MatrixDX matrix, double[ ] target )
        {
            if ( ( matrix.sizeX * matrix.sizeY ) != target.Length )
                throw new ArgumentException(
                    "MatrixDX.ToArray: element count of MatrixDX and array must be equal, Abort!",
                    "( ( matrix.sizeX * matrix.sizeY ) != target.Length )" );

            matrix.SynchronizeCPU( );
            for ( int posY = 0; posY < matrix.sizeY; posY++ )
                for ( int posX = 0; posX < matrix.sizeX; posX++ )
                    target[ ( posY * matrix.sizeX ) + posX ] =
                        matrix.data[ posX, posY ];

        }   // end: ToArray

        // ----------------------------------------------       file functions

        /// <summary>
        /// Saves the 'MatrixDX' in its own file ( 'public string fileName' !).
        /// </summary>
        public void SaveMatrixLocal( )
        {
            string tempName = fileName + ".tmp";   // the old file stays until the new one is complete
            using var stream = File.Open( tempName, FileMode.Create );
            using ( var writer = new BinaryWriter( stream ) )
                SaveDataToWriter( writer );
            File.Move( tempName, fileName, true );

        }   // end: SaveMatrixLocal

        /// <summary>
        /// a traditional save routine ( binary ), the same format as 'Matrix'
        /// </summary>
        /// <param name="writer">given 'BinaryWriter'</param>
        public void SaveDataToWriter( BinaryWriter writer )
        {
            SynchronizeCPU( );

            writer.Write( sizeX );
            writer.Write( sizeY );
            for ( int posX = 0; posX < sizeX; posX++ )
            {
                for ( int posY = 0; posY < sizeY; posY++ )
                {
                    writer.Write( data[ posX, posY ] );

                }

            }

        }   // end: SaveDataToWriter

        /// <summary>
        /// Loads the 'MatrixDX' from its own file ( 'public string fileName' !).
        /// </summary>
        public void LoadMatrixLocal( )
        {
            using var stream = File.Open( fileName, FileMode.Open );
            using var reader = new BinaryReader( stream );
            LoadDataFromReader( reader );

        }   // end: LoadMatrixLocal

        /// <summary>
        /// A traditional load routine ( binary ), the same format as 'Matrix'.
        /// </summary>
        /// <param name="reader">given 'BinaryReader'</param>
        public void LoadDataFromReader( BinaryReader reader )
        {
            CheckDisposed( this );
            // first read everything, then replace: a broken file leaves the 'MatrixDX' as it was
            int newSizeX = reader.ReadInt32( );
            int newSizeY = reader.ReadInt32( );
            if ( ( newSizeX < 1 ) || ( newSizeY < 0 ) )
                throw new InvalidDataException(
                    $"MatrixDX.LoadDataFromReader: X-size must be at least 1, Y-size at least 0 ( read [ {newSizeX}, {newSizeY} ] ), Abort!" );
            double[ , ] newData = new double[ newSizeX, newSizeY ];
            for ( int posX = 0; posX < newSizeX; posX++ )
            {
                for ( int posY = 0; posY < newSizeY; posY++ )
                {
                    newData[ posX, posY ] = reader.ReadDouble( );

                }

            }
            // the new GPU-side first, then the old one is freed
            BufferDX newDx = accelerator.Allocate( newSizeX * newSizeY );
            accelerator.Free( dataDx );
            dataDx = newDx;
            sizeX = newSizeX;
            sizeY = newSizeY;
            data = newData;

            SynchronizeGPU( );

        }   // end: LoadDataFromReader

        // ---------------------------------------      Dispose

        /// <summary>
        /// Frees the GPU-side of this 'MatrixDX' ( 'dataDx' and the element
        /// for 'MS_Sum( )' ). Afterwards only the CPU-side 'data'
        /// may be used. The 'AcceleratorDX' stays: it is shared by all instances.
        /// Without 'Dispose' the garbage collector frees it ( finalizer ), but later.
        /// A second call does nothing.
        /// </summary>
        public void Dispose( )
        {
            FreeGpuSide( );
            GC.SuppressFinalize( this );

        }   // end: Dispose

        /// <summary>
        /// Finalizer: frees the GPU-side of a 'MatrixDX' that was not disposed
        /// ( like the buffers of ILGPU in 'MatrixILGPU' ). Without it the memory of
        /// every dropped 'MatrixDX' would stay until the program ends
        /// ( measured 18.12.26: 400 matrices [ 500, 500 ] kept 781 MB ).
        /// </summary>
        ~MatrixDX( )
        {
            FreeGpuSide( );

        }   // end: ~MatrixDX

        /// <summary>
        /// frees 'dataDx' and 'sumDx' once; a buffer still used by recorded
        /// kernels is released after their execution ( 'AcceleratorDX.Free' )
        /// </summary>
        void FreeGpuSide( )
        {
            if ( isDisposed )
                return;
            isDisposed = true;
            // a constructor stopped by a wrong size has no GPU-side
            if ( ( accelerator == null ) || ( dataDx == null ) )
                return;
            accelerator.Free( dataDx );
            if ( sumDx != null )
                accelerator.Free( sumDx );

        }   // end: FreeGpuSide

        // ---------------------------------------      inside

        /// <summary>
        /// Throws an 'ObjectDisposedException', if one of the given
        /// matrices was disposed: its GPU-side is gone.
        /// Throws an 'InvalidOperationException', if they are not all on the
        /// same device: a kernel can not read the GPU-side of another device.
        /// </summary>
        /// <param name="matrices">the matrices used by the calling function</param>
        static void CheckDisposed( params MatrixDX[ ] matrices )
        {
            foreach ( MatrixDX matrix in matrices )
                ObjectDisposedException.ThrowIf( matrix.isDisposed, matrix );
            foreach ( MatrixDX matrix in matrices )
                if ( matrix.accelerator != matrices[ 0 ].accelerator )
                    throw new InvalidOperationException(
                        $"MatrixDX: the matrices are on different devices ( '{matrices[ 0 ].accelerator.Name}' and '{matrix.accelerator.Name}' ), Abort!" );

        }   // end: CheckDisposed

        /// <summary>
        /// DirectX: records a flat kernel over all elements of 'a'
        /// ( u0 = a, u1 = b, u2 = z; z may be a itself )
        /// </summary>
        static void Flat( string kernel, MatrixDX a, MatrixDX? b, MatrixDX z, double value )
        {
            int count = a.sizeX * a.sizeY;
            ( uint groupsX, uint groupsY ) = AcceleratorDX.FlatGroups( count );
            a.accelerator.Dispatch( kernel, ( uint )count, 0, 0, 0, value,
                a.dataDx, b?.dataDx, z.dataDx, groupsX, groupsY );

        }   // end: Flat

        /// <summary>
        /// the elements of a 'double[ , ]' as one span, in the order of the memory
        /// ( [ x, y ] at x * sizeY + y, like the GPU-side )
        /// </summary>
        static Span<double> Elements( double[ , ] field )
        {
            return ( MemoryMarshal.CreateSpan(
                ref Unsafe.As<byte, double>( ref MemoryMarshal.GetArrayDataReference( field ) ), field.Length ) );

        }   // end: Elements

    }   // end: class MatrixDX

}   // end: namespace MatrixFFN.Tools
